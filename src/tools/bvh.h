// Binned-SAH BVH2 builder (16 bins x 3 axes, leaf <= 4 prims, OpenMP).
//
// Output convention (matches cs2_types.h CS2BVHNode):
//   internal: count == 0, left_first = left child index, right child = left_first + 1
//   leaf:     count  > 0, left_first = -(first_prim + 1)
// Node 0 is the root; children are always allocated in contiguous pairs.
// The returned permutation `order` maps new prim slot -> original prim index,
// so callers reorder their primitive arrays in place and need no index buffer.
//
// Build is deterministic: big nodes (>= kParallelThresh prims) are split
// sequentially with data-parallel binning, the remaining subtrees are built
// independently in parallel, then the tree is re-laid out in pairwise-DFS
// order so node indices do not depend on thread scheduling.
#pragma once
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#include "engine/types.h"

namespace bvh {

constexpr int kBins = 16;
constexpr int kMaxLeaf = 4;
constexpr uint32_t kParallelThresh = 1u << 16;
constexpr float kTraversalCost = 1.0f;  // relative to one triangle test

struct AABB {
    float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    void grow(const float* p) {
        for (int k = 0; k < 3; ++k) { mn[k] = std::min(mn[k], p[k]); mx[k] = std::max(mx[k], p[k]); }
    }
    void grow(const AABB& b) {
        for (int k = 0; k < 3; ++k) { mn[k] = std::min(mn[k], b.mn[k]); mx[k] = std::max(mx[k], b.mx[k]); }
    }
    bool valid() const { return mn[0] <= mx[0]; }
    float area() const {
        if (!valid()) return 0.0f;
        float dx = mx[0] - mn[0], dy = mx[1] - mn[1], dz = mx[2] - mn[2];
        return 2.0f * (dx * dy + dy * dz + dz * dx);
    }
};

struct Stats {
    uint32_t nodes = 0, leaves = 0, max_depth = 0, max_leaf = 0;
    double avg_leaf = 0.0, sah_cost = 0.0, avg_leaf_depth = 0.0;
    double build_ms = 0.0;
};

struct TNode {
    AABB box;
    int32_t left = -1;  // temp index of left child (right = left + 1), -1 for leaf
    uint32_t first = 0, count = 0;
};

class Builder {
public:
    // prim_box[i] = bounds of primitive i, prim_c[i*3..] = centroid.
    Builder(const std::vector<AABB>& prim_box, const std::vector<float>& prim_c)
        : box_(prim_box), cen_(prim_c) {}

    void build(std::vector<CS2BVHNode>& out_nodes, std::vector<uint32_t>& order, Stats& st) {
        double t0 = omp_get_wtime();
        const uint32_t n = (uint32_t)box_.size();
        order.resize(n);
        for (uint32_t i = 0; i < n; ++i) order[i] = i;
        idx_ = order.data();
        out_nodes.clear();
        if (n == 0) { st = Stats{}; return; }
        tmp_.assign(2 * (size_t)n, TNode{});
        next_.store(1);
        tmp_[0].first = 0;
        tmp_[0].count = n;

        // Phase 1: split big nodes with data-parallel binning.
        std::vector<uint32_t> big{0}, small;
        while (!big.empty()) {
            uint32_t ni = big.back();
            big.pop_back();
            split(ni, true);
            if (tmp_[ni].left >= 0) {
                for (int c = 0; c < 2; ++c) {
                    uint32_t ci = (uint32_t)tmp_[ni].left + (uint32_t)c;
                    (tmp_[ci].count >= kParallelThresh ? big : small).push_back(ci);
                }
            }
        }
        // Phase 2: independent subtrees in parallel, biggest first.
        std::sort(small.begin(), small.end(), [&](uint32_t a, uint32_t b) {
            return tmp_[a].count != tmp_[b].count ? tmp_[a].count > tmp_[b].count : a < b;
        });
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < small.size(); ++i) build_serial(small[i]);

        relayout(out_nodes, st);
        st.build_ms = (omp_get_wtime() - t0) * 1e3;
        tmp_.clear();
        tmp_.shrink_to_fit();
    }

private:
    const std::vector<AABB>& box_;
    const std::vector<float>& cen_;
    uint32_t* idx_ = nullptr;
    std::vector<TNode> tmp_;
    std::atomic<uint32_t> next_{1};

    struct Bin { AABB box; uint32_t cnt = 0; };

    void build_serial(uint32_t root) {
        std::vector<uint32_t> stack{root};
        while (!stack.empty()) {
            uint32_t ni = stack.back();
            stack.pop_back();
            split(ni, false);
            if (tmp_[ni].left >= 0) {
                stack.push_back((uint32_t)tmp_[ni].left);
                stack.push_back((uint32_t)tmp_[ni].left + 1);
            }
        }
    }

    // Compute node bounds, choose split, partition, allocate children (or make leaf).
    void split(uint32_t ni, bool par) {
        TNode& nd = tmp_[ni];
        const uint32_t first = nd.first, count = nd.count;
        AABB nb, cb;
        if (par) {
#pragma omp parallel
            {
                AABB lnb, lcb;
#pragma omp for nowait schedule(static)
                for (uint32_t i = first; i < first + count; ++i) {
                    uint32_t p = idx_[i];
                    lnb.grow(box_[p]);
                    lcb.grow(&cen_[3 * (size_t)p]);
                }
#pragma omp critical
                { nb.grow(lnb); cb.grow(lcb); }
            }
        } else {
            for (uint32_t i = first; i < first + count; ++i) {
                uint32_t p = idx_[i];
                nb.grow(box_[p]);
                cb.grow(&cen_[3 * (size_t)p]);
            }
        }
        nd.box = nb;
        if (count == 1) return;

        // Binning on all 3 axes.
        Bin bins[3][kBins];
        float scale[3];
        for (int a = 0; a < 3; ++a) {
            float ext = cb.mx[a] - cb.mn[a];
            scale[a] = ext > 1e-12f ? (float)kBins / ext : 0.0f;
        }
        auto bin_of = [&](uint32_t p, int a) {
            int b = (int)((cen_[3 * (size_t)p + a] - cb.mn[a]) * scale[a]);
            return std::min(std::max(b, 0), kBins - 1);
        };
        if (par) {
#pragma omp parallel
            {
                Bin lb[3][kBins];
#pragma omp for nowait schedule(static)
                for (uint32_t i = first; i < first + count; ++i) {
                    uint32_t p = idx_[i];
                    for (int a = 0; a < 3; ++a) {
                        if (scale[a] == 0.0f) continue;
                        Bin& b = lb[a][bin_of(p, a)];
                        b.box.grow(box_[p]);
                        ++b.cnt;
                    }
                }
#pragma omp critical
                for (int a = 0; a < 3; ++a)
                    for (int k = 0; k < kBins; ++k) { bins[a][k].box.grow(lb[a][k].box); bins[a][k].cnt += lb[a][k].cnt; }
            }
        } else {
            for (uint32_t i = first; i < first + count; ++i) {
                uint32_t p = idx_[i];
                for (int a = 0; a < 3; ++a) {
                    if (scale[a] == 0.0f) continue;
                    Bin& b = bins[a][bin_of(p, a)];
                    b.box.grow(box_[p]);
                    ++b.cnt;
                }
            }
        }

        // SAH sweep: cost = Ct + (A_L*N_L + A_R*N_R) / A.
        float best = FLT_MAX;
        int best_axis = -1, best_split = -1;
        const float inv_area = 1.0f / std::max(nb.area(), 1e-20f);
        for (int a = 0; a < 3; ++a) {
            if (scale[a] == 0.0f) continue;
            float right_cost[kBins];
            AABB acc;
            uint32_t cnt = 0;
            for (int k = kBins - 1; k > 0; --k) {
                acc.grow(bins[a][k].box);
                cnt += bins[a][k].cnt;
                right_cost[k] = acc.area() * (float)cnt;
            }
            acc = AABB{};
            cnt = 0;
            for (int k = 0; k < kBins - 1; ++k) {
                acc.grow(bins[a][k].box);
                cnt += bins[a][k].cnt;
                if (cnt == 0 || cnt == count) continue;
                float c = kTraversalCost + (acc.area() * (float)cnt + right_cost[k + 1]) * inv_area;
                if (c < best) { best = c; best_axis = a; best_split = k; }
            }
        }

        const float leaf_cost = (float)count;
        if (count <= (uint32_t)kMaxLeaf && (best_axis < 0 || leaf_cost <= best)) return;  // leaf

        uint32_t mid;
        if (best_axis >= 0) {
            uint32_t* it = std::partition(idx_ + first, idx_ + first + count,
                                          [&](uint32_t p) { return bin_of(p, best_axis) <= best_split; });
            mid = (uint32_t)(it - idx_);
        } else {
            mid = first + count / 2;  // all centroids coincide: object-median split
        }
        if (mid == first || mid == first + count) mid = first + count / 2;

        uint32_t c = next_.fetch_add(2);
        nd.left = (int32_t)c;
        tmp_[c].first = first;
        tmp_[c].count = mid - first;
        tmp_[c + 1].first = mid;
        tmp_[c + 1].count = first + count - mid;
    }

    void relayout(std::vector<CS2BVHNode>& out, Stats& st) {
        const uint32_t used = next_.load();
        out.assign(used, CS2BVHNode{});
        st = Stats{};
        const float root_area = std::max(tmp_[0].box.area(), 1e-20f);
        struct Item { uint32_t src, dst, depth; };
        std::vector<Item> stack{{0, 0, 0}};
        uint32_t write = 1;
        uint64_t leaf_prims = 0, leaf_depth_sum = 0;
        while (!stack.empty()) {
            Item it = stack.back();
            stack.pop_back();
            const TNode& t = tmp_[it.src];
            CS2BVHNode& o = out[it.dst];
            for (int k = 0; k < 3; ++k) { o.bmin[k] = t.box.mn[k]; o.bmax[k] = t.box.mx[k]; }
            st.max_depth = std::max(st.max_depth, it.depth);
            const float rel = t.box.area() / root_area;
            if (t.left < 0) {
                o.left_first = -(int32_t)(t.first + 1);
                o.count = (int32_t)t.count;
                ++st.leaves;
                leaf_prims += t.count;
                leaf_depth_sum += it.depth;
                st.max_leaf = std::max(st.max_leaf, t.count);
                st.sah_cost += rel * t.count;
            } else {
                o.left_first = (int32_t)write;
                o.count = 0;
                st.sah_cost += rel * kTraversalCost;
                // push right first so left subtree is laid out first (DFS pairwise order)
                stack.push_back({(uint32_t)t.left + 1, write + 1, it.depth + 1});
                stack.push_back({(uint32_t)t.left, write, it.depth + 1});
                write += 2;
            }
        }
        out.resize(write);
        st.nodes = write;
        st.avg_leaf = st.leaves ? (double)leaf_prims / st.leaves : 0.0;
        st.avg_leaf_depth = st.leaves ? (double)leaf_depth_sum / st.leaves : 0.0;
    }
};

}  // namespace bvh
