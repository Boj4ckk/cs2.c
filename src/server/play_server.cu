/* cs2_play_server.cu — Live 64 Hz interactive CS2 V2 GPU streaming server.
 * Renders real Valve V2 maps (de_dust2, de_mirage, de_inferno, de_nuke) with
 * real 3D SAS/Phoenix + weapon models, 2048^2 Valve GI lightmaps, BLEND decals,
 * volumetric smoke/molotov/flashbangs, exact recoil, and .nav bots on GPU 0,
 * hardware-encodes RGB -> JPEG on GPU with nvJPEG, and streams over TCP to MacBook.
 */
#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <cuda_runtime.h>
#include <nvjpeg.h>

#include "engine/map_loader.h"
#include "renderer/raytracer.h"
#include "game/sim.h"
#include "engine/types.h"
#include "game/weapons.cuh"

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

#define CS2_PLAY_IN_MAGIC     0x31495043u /* "CPI1" */
#define CS2_PLAY_OUT_MAGIC    0x314F5043u /* "CPO1" (header + JPEG) */
#define CS2_PLAY_OUT_MAGIC_V2 0x324F5043u /* "CPO2" (header + CS2PlayExtV2 + JPEG) */

/* Client -> Server (40 bytes) */
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    float move_fwd;
    float move_right;
    float delta_yaw;
    float delta_pitch;
    uint32_t buttons;
    int32_t weapon_req;
    uint8_t cmd;      /* 0=step, 1=switch_map, 2=switch_mode, 3=reset, 4=toggle_shadows, 5=set_res, 6=toggle 2x RGSS AA */
    uint8_t arg;      /* map_id (0..3) or mode (0..4) or res_id (0=960x540, 1=1280x720, 2=640x360) */
    uint16_t pad;
    uint32_t pad2;
} CS2PlayInput;

/* Server -> Client (84 bytes + jpeg_len bytes) */
typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t seq;
    uint32_t tick;
    uint16_t width;
    uint16_t height;
    uint32_t jpeg_len;

    int16_t hp;
    int16_t armor;
    int16_t clip;
    int16_t reserve;
    uint8_t weapon_id;
    uint8_t team;
    uint8_t alive;
    uint8_t map_id;

    uint8_t mode;
    uint8_t he_count;
    uint8_t flash_count;
    uint8_t smoke_count;
    uint8_t molotov_count;
    uint8_t bomb_planted;
    uint8_t shadows;
    uint8_t winner;

    int16_t kills;
    int16_t deaths;
    float speed;
    float pos_x;
    float pos_y;
    float pos_z;
    float yaw;
    float pitch;
    float round_sec;
    float bomb_timer;
    uint32_t render_us;
    uint32_t enc_us;
} CS2PlayHeader;
static_assert(sizeof(CS2PlayHeader) == 84, "CS2PlayHeader must stay 84 bytes (cs2play.py OUT_FMT)");

/* V2 extension (cs2play.py OUT_V2_EXT_FMT), sent right after the header when magic == CPO2. */
typedef struct __attribute__((packed)) {
    uint8_t id;      /* 1..22 matching SFX_FILES in cs2play.py; 0 = empty */
    uint8_t pan_u8;  /* 0=full left, 128=center, 255=full right */
    uint8_t gain_u8; /* 0..255 volume */
    uint8_t pad;
} CS2PlaySfx;

typedef struct __attribute__((packed)) {
    float x, y;
    uint8_t team;
    uint8_t alive;
    uint8_t firing;
    uint8_t is_me;
} CS2PlayBlip;

typedef struct __attribute__((packed)) {
    CS2PlaySfx  sfx[4];         /* 16 bytes */
    CS2PlayBlip blips[10];      /* 120 bytes */
    float       site_a[2];      /* 8 bytes */
    float       site_b[2];      /* 8 bytes */
    uint8_t     has_kill;
    uint8_t     killer_idx;
    uint8_t     victim_idx;
    uint8_t     kill_weapon;
    uint8_t     kill_headshot;
    uint8_t     aa_samples;
    uint8_t     killer_team;
    uint8_t     victim_team;
    uint8_t     pad[8];
} CS2PlayExtV2;
static_assert(sizeof(CS2PlaySfx) == 4, "CS2PlaySfx 4 bytes");
static_assert(sizeof(CS2PlayBlip) == 12, "CS2PlayBlip 12 bytes");
static_assert(sizeof(CS2PlayExtV2) == 168, "CS2PlayExtV2 must be 168 bytes (cs2play.py OUT_V2_EXT_SIZE)");

/* SFX ids (cs2play.py SFX_FILES). Weapon fire ids equal the sim weapon id (Glock 1 .. AWP 6). */
enum {
    SFX_AWP_BOLT = 7, SFX_CLIPOUT = 8, SFX_CLIPIN = 9, SFX_BOLT = 10, SFX_DRAW = 11,
    SFX_STEP1 = 12, SFX_BODY_HIT = 15, SFX_HEADSHOT = 16, SFX_DEATH = 17,
    SFX_HE = 18, SFX_FLASH = 19, SFX_SMOKE = 20, SFX_MOLOTOV = 21, SFX_BOUNCE = 22
};
#define SFX_MAX_RANGE   2800.0f  /* in: farther events are inaudible */
#define SFX_REF_DIST    450.0f   /* in: attenuation 1 / (1 + (d / ref)^2) */
#define SFX_STEP_DIST   74.0f    /* in of ground travel per footstep */
#define SFX_STEP_SPEED  130.0f   /* u/s: slower (walking) is silent, as in CS2 */
#define SFX_MAX_CAND    32

/* Per-tick audio/killfeed builder: candidates are collected, then the 4 loudest are sent. */
struct SfxFrame {
    CS2PlaySfx cand[SFX_MAX_CAND];
    int n;
    float eye[3];
    float right[2];
};

static uint8_t u8_clamp(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 255.0f) return 255;
    return (uint8_t)(v + 0.5f);
}

static void emit_sfx(SfxFrame* f, int id, float wx, float wy, float wz, float base_gain, int is_local) {
    if (f->n >= SFX_MAX_CAND || id <= 0) return;
    CS2PlaySfx e;
    e.id = (uint8_t)id;
    e.pad = 0;
    if (is_local) {
        e.pan_u8 = 128;
        e.gain_u8 = u8_clamp(base_gain * 255.0f);
    } else {
        float dx = wx - f->eye[0], dy = wy - f->eye[1], dz = wz - f->eye[2];
        float d = sqrtf(dx * dx + dy * dy + dz * dz);
        if (d > SFX_MAX_RANGE) return;
        float att = 1.0f / (1.0f + (d / SFX_REF_DIST) * (d / SFX_REF_DIST));
        float hxy = sqrtf(dx * dx + dy * dy);
        float pan = hxy > 1e-3f ? (dx * f->right[0] + dy * f->right[1]) / hxy : 0.0f;
        e.pan_u8 = u8_clamp((pan * 0.5f + 0.5f) * 255.0f);
        e.gain_u8 = u8_clamp(base_gain * att * 255.0f);
        if (e.gain_u8 == 0) return;
    }
    f->cand[f->n++] = e;
}

/* Keep the 4 loudest candidates (stable for equal gains: earlier events win). */
static void pick_sfx(const SfxFrame* f, CS2PlayExtV2* ext) {
    int used[SFX_MAX_CAND] = {0};
    for (int s = 0; s < 4; ++s) {
        int best = -1;
        for (int k = 0; k < f->n; ++k)
            if (!used[k] && (best < 0 || f->cand[k].gain_u8 > f->cand[best].gain_u8)) best = k;
        if (best < 0) break;
        used[best] = 1;
        ext->sfx[s] = f->cand[best];
    }
}

struct AudioTrack {
    int have_prev;
    CS2EnvState prev;
    float step_dist[CS2_MAX_PLAYERS];
    uint8_t step_idx[CS2_MAX_PLAYERS];
};

/* Diff prev -> cur and fill the V2 extension (sfx, blips, sites, killfeed). */
static void build_ext_v2(AudioTrack* at, const CS2EnvState* cur, const CS2Map* map, uint8_t aa_samples, CS2PlayExtV2* ext) {
    memset(ext, 0, sizeof(*ext));
    ext->aa_samples = aa_samples;
    int ci = cur->controlled_idx;
    if (ci < 0 || ci >= CS2_MAX_PLAYERS) ci = 0;
    const int np = cur->num_players < CS2_MAX_PLAYERS ? cur->num_players : CS2_MAX_PLAYERS;

    for (int k = 0; k < 10 && k < np; ++k) {
        const CS2PlayerState* q = &cur->players[k];
        ext->blips[k].x = q->pos[0];
        ext->blips[k].y = q->pos[1];
        ext->blips[k].team = q->team;
        ext->blips[k].alive = q->alive;
        ext->blips[k].firing = q->muzzle_ttl > 0;
        ext->blips[k].is_me = k == ci;
    }
    ext->site_a[0] = 0.5f * (map->hdr.site_a_min[0] + map->hdr.site_a_max[0]);
    ext->site_a[1] = 0.5f * (map->hdr.site_a_min[1] + map->hdr.site_a_max[1]);
    ext->site_b[0] = 0.5f * (map->hdr.site_b_min[0] + map->hdr.site_b_max[0]);
    ext->site_b[1] = 0.5f * (map->hdr.site_b_min[1] + map->hdr.site_b_max[1]);

    /* new episode (auto-reset / reset / map switch): no diff, re-arm the footstep accumulators */
    if (!at->have_prev || at->prev.ep_count != cur->ep_count || at->prev.num_players != cur->num_players) {
        at->prev = *cur;
        at->have_prev = 1;
        memset(at->step_dist, 0, sizeof(at->step_dist));
        return;
    }
    const CS2EnvState* prev = &at->prev;
    const CS2PlayerState* me = &cur->players[ci];

    SfxFrame f;
    memset(&f, 0, sizeof(f));
    const float eye_h = CS2_EYE_STAND_Z + (CS2_EYE_DUCK_Z - CS2_EYE_STAND_Z) * me->duck_amount;
    f.eye[0] = me->pos[0]; f.eye[1] = me->pos[1]; f.eye[2] = me->pos[2] + eye_h;
    const float yr = me->yaw * 0.017453292519943295f;
    f.right[0] = sinf(yr); f.right[1] = -cosf(yr);

    int kill_done = 0;
    for (int i = 0; i < np; ++i) {
        const CS2PlayerState* c = &cur->players[i];
        const CS2PlayerState* p = &prev->players[i];
        const int local = i == ci;
        const float ex = c->pos[0], ey = c->pos[1], ez = c->pos[2] + 56.0f;
        const int same_wpn = c->weapon_id == p->weapon_id;

        /* weapon fire (Glock 1 .. AWP 6 == sim weapon id) */
        if (same_wpn && c->weapon_id >= CS2_WPN_GLOCK && c->weapon_id <= CS2_WPN_AWP &&
            (c->clip < p->clip || c->muzzle_ttl > p->muzzle_ttl))
            emit_sfx(&f, c->weapon_id, ex, ey, ez, local ? 0.85f : 1.0f, local);
        /* AWP bolt cycle */
        if (same_wpn && c->weapon_id == CS2_WPN_AWP && p->fire_cooldown > 1.05f && c->fire_cooldown <= 1.05f && c->alive)
            emit_sfx(&f, SFX_AWP_BOLT, ex, ey, ez, local ? 0.7f : 0.6f, local);
        /* reload: start / magazine in at 45% done / complete */
        if (same_wpn && c->alive) {
            const float rt = cs2_weapon_spec(c->weapon_id)->reload_time;
            if (c->reload_timer > p->reload_timer) emit_sfx(&f, SFX_CLIPOUT, ex, ey, ez, local ? 0.7f : 0.5f, local);
            else if (p->reload_timer > 0.55f * rt && c->reload_timer <= 0.55f * rt && c->reload_timer > 0.0f)
                emit_sfx(&f, SFX_CLIPIN, ex, ey, ez, local ? 0.7f : 0.5f, local);
            else if (p->reload_timer > 0.0f && c->reload_timer == 0.0f)
                emit_sfx(&f, SFX_BOLT, ex, ey, ez, local ? 0.7f : 0.5f, local);
        }
        /* weapon draw (local only) */
        if (local && c->alive && !same_wpn) emit_sfx(&f, SFX_DRAW, ex, ey, ez, 0.6f, 1);
        /* footsteps: running on the ground, not crouched */
        if (c->alive && p->alive) {
            float dx = c->pos[0] - p->pos[0], dy = c->pos[1] - p->pos[1];
            float d = hypotf(dx, dy);
            float spd = hypotf(c->vel[0], c->vel[1]);
            if ((c->flags & CS2_FL_ONGROUND) && spd > SFX_STEP_SPEED && c->duck_amount < 0.3f && d < 40.0f) {
                at->step_dist[i] += d;
                if (at->step_dist[i] >= SFX_STEP_DIST) {
                    at->step_dist[i] -= SFX_STEP_DIST;
                    emit_sfx(&f, SFX_STEP1 + at->step_idx[i] % 3, c->pos[0], c->pos[1], c->pos[2], local ? 0.55f : 0.75f, local);
                    at->step_idx[i]++;
                }
            }
        }
        /* death + killfeed */
        if (p->alive && !c->alive) {
            emit_sfx(&f, SFX_DEATH, ex, ey, ez, local ? 0.9f : 0.8f, local);
            if (!kill_done) {
                int killer = -1;
                for (int j = 0; j < np; ++j) {
                    if (j == i || cur->players[j].kills <= prev->players[j].kills) continue;
                    if (killer < 0 || (cur->players[j].team != c->team && cur->players[killer].team == c->team)) killer = j;
                }
                ext->has_kill = 1;
                ext->victim_idx = (uint8_t)i;
                ext->victim_team = c->team;
                ext->killer_idx = (uint8_t)(killer >= 0 ? killer : i);   /* no killer (fall / own grenade): self */
                ext->killer_team = killer >= 0 ? cur->players[killer].team : c->team;
                ext->kill_weapon = killer >= 0 ? cur->players[killer].weapon_id : c->weapon_id;
                ext->kill_headshot = p->hp >= 70;
                kill_done = 1;
            }
        }
    }
    /* hit marker on the local player's shot: headshot if any enemy lost >= 70 hp this tick */
    if (me->hit_marker_ttl > prev->players[ci].hit_marker_ttl) {
        int big = 0;
        for (int j = 0; j < np; ++j)
            if (cur->players[j].team != me->team && prev->players[j].hp - cur->players[j].hp >= 70) big = 1;
        emit_sfx(&f, big ? SFX_HEADSHOT : SFX_BODY_HIT, f.eye[0], f.eye[1], f.eye[2], 0.8f, 1);
    }
    /* grenades */
    for (int k = 0; k < CS2_MAX_GRENADES; ++k) {
        const CS2Grenade* g = &cur->grenades[k];
        const CS2Grenade* pg = &prev->grenades[k];
        if (pg->active && (!g->active || g->type != pg->type)) {   /* HE / flash detonation */
            if (pg->type == CS2_GREN_HE) emit_sfx(&f, SFX_HE, pg->pos[0], pg->pos[1], pg->pos[2], 1.0f, 0);
            else if (pg->type == CS2_GREN_FLASH) emit_sfx(&f, SFX_FLASH, pg->pos[0], pg->pos[1], pg->pos[2], 0.9f, 0);
        } else if (g->active && pg->active && g->bounces > pg->bounces) {
            emit_sfx(&f, SFX_BOUNCE, g->pos[0], g->pos[1], g->pos[2], 0.5f, 0);
        }
    }
    for (int k = 0; k < CS2_MAX_SMOKES; ++k) {
        const CS2SmokeCloud* sm = &cur->smokes[k];
        if (sm->active && (!prev->smokes[k].active || sm->ttl > prev->smokes[k].ttl)) {
            emit_sfx(&f, SFX_SMOKE, sm->pos[0], sm->pos[1], sm->pos[2], 0.8f, 0);
            break;
        }
    }
    for (int k = 0; k < CS2_MAX_FIRES; ++k) {
        const CS2FireZone* fz = &cur->fires[k];
        if (fz->active && (!prev->fires[k].active || fz->ttl > prev->fires[k].ttl)) {
            emit_sfx(&f, SFX_MOLOTOV, fz->pos[0], fz->pos[1], fz->pos[2], 0.9f, 0);
            break;
        }
    }
    pick_sfx(&f, ext);
    at->prev = *cur;
}

static const char* kMaps[4] = {"de_dust2", "de_mirage", "de_inferno", "de_nuke"};

static int read_all(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        got += (size_t)r;
    }
    return 0;
}

static int write_all(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        sent += (size_t)w;
    }
    return 0;
}

struct PlayState {
    CS2Map host_map;
    CS2Map dev_map;
    int map_loaded;
    uint8_t map_id;
    uint8_t mode;
    uint8_t shadows;
    uint8_t aa_samples;   /* 1 = 1 SPP, 2 = 2x rotated-grid SSAA (default) */
    int width;
    int height;
    uint32_t seed;

    CS2EnvState* d_env;
    CS2Action* d_act;
    float* d_rew;
    uint8_t* d_done;
    uint8_t* d_rgb;
    size_t rgb_cap;

    nvjpegHandle_t nvj;
    nvjpegEncoderState_t nvj_state;
    nvjpegEncoderParams_t nvj_params;
    uint8_t* jpeg_buf;
    size_t jpeg_cap;
    cudaStream_t stream;
};

static int load_map(PlayState* s, uint8_t map_id) {
    if (map_id >= 4) map_id = 0;
    if (s->map_loaded) {
        cudaStreamSynchronize(s->stream);
        cs2_map_free_gpu(&s->dev_map);
        cs2_map_free_host(&s->host_map);
        s->map_loaded = 0;
    }
    char path[256];
    const char* dd = getenv("CS2SIM_DATA_DIR"); if (!dd || !*dd) dd = "data";
    snprintf(path, sizeof(path), "%s/cache/%s.cs2map", dd, kMaps[map_id]);
    double t0 = now_ms();
    if (cs2_map_load_host(path, &s->host_map) != 0) {
        fprintf(stderr, "[play] load_host %s failed: %s\n", path, cs2_map_last_error());
        return -1;
    }
    if (cs2_map_upload_gpu(&s->host_map, &s->dev_map) != 0) {
        fprintf(stderr, "[play] upload_gpu %s failed: %s\n", path, cs2_map_last_error());
        cs2_map_free_host(&s->host_map);
        return -1;
    }
    s->map_loaded = 1;
    {
        char vbuf[512];
        const char* dd_v = getenv("CS2SIM_DATA_DIR"); if (!dd_v || !*dd_v) dd_v = "data";
        snprintf(vbuf, sizeof(vbuf), "%s/vpost/%s_vprof.bin", dd_v, s->host_map.hdr.map_name);
        cs2_render_load_visual_profile(vbuf);
        snprintf(vbuf, sizeof(vbuf), "%s/vpost/%s_lut32.bin", dd_v, s->host_map.hdr.map_name);
        cs2_render_load_lut32(vbuf);
        snprintf(vbuf, sizeof(vbuf), "%s/cache/cs2_skel.bin", dd_v); cs2_render_load_skeleton(vbuf);
    }
    s->map_id = map_id;
    double dt = now_ms() - t0;
    fprintf(stderr, "[play] loaded %s in %.1f ms (vis=%u, nav=%u, models=%u)\n",
            kMaps[map_id], dt, s->host_map.hdr.num_vis_tris,
            s->host_map.hdr.num_nav_areas, s->host_map.models.hdr.num_models);
    return 0;
}

static void reset_match(PlayState* s) {
    s->seed += 1337u;
    cs2_sim_reset_gpu(s->d_env, 1, &s->dev_map, s->seed, s->mode, s->stream);
    cudaStreamSynchronize(s->stream);
}

static int ensure_rgb_buf(PlayState* s, int w, int h) {
    size_t need = (size_t)w * (size_t)h * 3u;
    if (need > s->rgb_cap) {
        if (s->d_rgb) cudaFree(s->d_rgb);
        if (cudaMalloc(&s->d_rgb, need) != cudaSuccess) return -1;
        s->rgb_cap = need;
    }
    s->width = w;
    s->height = h;
    return 0;
}

struct SharedInput {
    pthread_mutex_t mu;
    int fd;
    int alive;
    uint32_t seq;
    float move_fwd;
    float move_right;
    float acc_yaw;
    float acc_pitch;
    uint32_t held_buttons;
    uint32_t oneshot_buttons;
    int32_t weapon_req;
    uint8_t cmd;
    uint8_t arg;
};

static void* input_reader_thread(void* arg) {
    SharedInput* si = (SharedInput*)arg;
    while (!g_stop) {
        CS2PlayInput in;
        if (read_all(si->fd, &in, sizeof(in)) != 0) break;
        if (in.magic != CS2_PLAY_IN_MAGIC) break;
        pthread_mutex_lock(&si->mu);
        si->seq = in.seq;
        si->move_fwd = in.move_fwd;
        si->move_right = in.move_right;
        si->acc_yaw += in.delta_yaw;
        si->acc_pitch += in.delta_pitch;
        si->held_buttons = in.buttons & 0x7Fu;
        si->oneshot_buttons |= (in.buttons & ~0x7Fu);
        if (in.weapon_req != 0) si->weapon_req = in.weapon_req;
        if (in.cmd != 0) {
            si->cmd = in.cmd;
            si->arg = in.arg;
        }
        pthread_mutex_unlock(&si->mu);
    }
    pthread_mutex_lock(&si->mu);
    si->alive = 0;
    pthread_mutex_unlock(&si->mu);
    return NULL;
}

static void handle_client(PlayState* s, int cfd) {
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int sndbuf = 512 * 1024;
    setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    fprintf(stderr, "[play] client connected (async 64Hz, map=%s mode=%u res=%dx%d)\n",
            kMaps[s->map_id], s->mode, s->width, s->height);

    SharedInput si;
    memset(&si, 0, sizeof(si));
    pthread_mutex_init(&si.mu, NULL);
    si.fd = cfd;
    si.alive = 1;
    pthread_t rthr;
    pthread_create(&rthr, NULL, input_reader_thread, &si);

    CS2EnvState h_env;
    AudioTrack* audio = (AudioTrack*)calloc(1, sizeof(AudioTrack));   /* prev_env + footstep accumulators */
    double next_tick_ms = now_ms();
    const double tick_period_ms = 1000.0 / 64.0;

    while (!g_stop) {
        CS2Action act;
        uint32_t seq;
        uint8_t cmd, arg;
        int client_alive;

        pthread_mutex_lock(&si.mu);
        client_alive = si.alive;
        seq = si.seq;
        act.move_fwd = si.move_fwd;
        act.move_right = si.move_right;
        act.delta_yaw = si.acc_yaw;
        act.delta_pitch = si.acc_pitch;
        act.buttons = si.held_buttons | si.oneshot_buttons;
        act.weapon_req = si.weapon_req;
        cmd = si.cmd;
        arg = si.arg;
        si.acc_yaw = 0.0f;
        si.acc_pitch = 0.0f;
        si.oneshot_buttons = 0;
        si.weapon_req = 0;
        si.cmd = 0;
        si.arg = 0;
        pthread_mutex_unlock(&si.mu);

        if (!client_alive) break;

        if (cmd == 1 && arg < 4 && arg != s->map_id) {
            if (load_map(s, arg) == 0) reset_match(s);
            audio->have_prev = 0;
            next_tick_ms = now_ms();
        } else if (cmd == 2 && arg <= 4) {
            s->mode = arg;
            reset_match(s);
            audio->have_prev = 0;
            next_tick_ms = now_ms();
        } else if (cmd == 3) {
            reset_match(s);
            audio->have_prev = 0;
        } else if (cmd == 4) {
            s->shadows = !s->shadows;
        } else if (cmd == 6) {
            s->aa_samples = (s->aa_samples >= 2) ? 1 : 2;
            fprintf(stderr, "[play] AA -> %s\n", s->aa_samples >= 2 ? "2x RGSS" : "off");
        } else if (cmd == 5) {
            if (arg == 0) ensure_rgb_buf(s, 960, 540);
            else if (arg == 1) ensure_rgb_buf(s, 1280, 720);
            else ensure_rgb_buf(s, 640, 360);
        }

        double t0 = now_ms();
        cudaMemcpyAsync(s->d_act, &act, sizeof(act), cudaMemcpyHostToDevice, s->stream);
        cs2_sim_step_gpu(s->d_env, s->d_act, s->d_rew, s->d_done, 1, &s->dev_map, 1, 1, s->stream);

        CS2RenderConfig rcfg;
        memset(&rcfg, 0, sizeof(rcfg));
        rcfg.width = s->width;
        rcfg.height = s->height;
        rcfg.fov_deg = 0.0f; /* CS2 Hor+ default: 106.26 deg on 16:9 */
        rcfg.shadows = s->shadows;
        rcfg.draw_viewmodel = 1;
        rcfg.draw_players = 1;
        rcfg.output_depth = 0;
        rcfg.lut_strength = 0.0f;
        rcfg.exposure_override = 0.0f;
        rcfg.contact_ao = 0.35f;
        rcfg.ssao_strength = 0.28f;
        rcfg.ssao_radius = 16.0f;
        rcfg.bloom_scale = 1.0f;
        rcfg.use_vpost_fog = 1;
        rcfg.use_local_lights = 1;
        rcfg.continuous_skinning = 1;
        rcfg.aa_samples = s->aa_samples;

        cs2_render_batch_gpu(s->d_env, 1, &s->dev_map, &rcfg, s->d_rgb, NULL, s->stream);
        cudaMemcpyAsync(&h_env, s->d_env, sizeof(h_env), cudaMemcpyDeviceToHost, s->stream);
        cudaStreamSynchronize(s->stream);
        double t1 = now_ms();

        /* Hardware GPU JPEG encode directly from device d_rgb! */
        nvjpegImage_t img;
        memset(&img, 0, sizeof(img));
        img.channel[0] = s->d_rgb;
        img.pitch[0] = (size_t)s->width * 3u;

        nvjpegEncodeImage(s->nvj, s->nvj_state, s->nvj_params, &img,
                          NVJPEG_INPUT_RGBI, s->width, s->height, s->stream);
        size_t jlen = 0;
        nvjpegEncodeRetrieveBitstream(s->nvj, s->nvj_state, NULL, &jlen, s->stream);
        if (jlen > s->jpeg_cap) {
            s->jpeg_cap = jlen + 65536;
            s->jpeg_buf = (uint8_t*)realloc(s->jpeg_buf, s->jpeg_cap);
        }
        nvjpegEncodeRetrieveBitstream(s->nvj, s->nvj_state, s->jpeg_buf, &jlen, s->stream);
        cudaStreamSynchronize(s->stream);
        double t2 = now_ms();

        int ci = h_env.controlled_idx;
        if (ci < 0 || ci >= CS2_MAX_PLAYERS) ci = 0;
        const CS2PlayerState* p = &h_env.players[ci];

        CS2PlayHeader hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = CS2_PLAY_OUT_MAGIC_V2;
        hdr.seq = seq;
        hdr.tick = (uint32_t)h_env.tick;
        hdr.width = (uint16_t)s->width;
        hdr.height = (uint16_t)s->height;
        hdr.jpeg_len = (uint32_t)jlen;
        hdr.hp = p->hp;
        hdr.armor = p->armor;
        hdr.clip = p->clip;
        hdr.reserve = p->reserve;
        hdr.weapon_id = p->weapon_id;
        hdr.team = p->team;
        hdr.alive = p->alive;
        hdr.map_id = s->map_id;
        hdr.mode = s->mode;
        hdr.he_count = p->he_count;
        hdr.flash_count = p->flash_count;
        hdr.smoke_count = p->smoke_count;
        hdr.molotov_count = p->molotov_count;
        hdr.bomb_planted = h_env.bomb_planted;
        hdr.shadows = s->shadows;
        hdr.winner = h_env.winner;
        hdr.kills = p->kills;
        hdr.deaths = p->deaths;
        hdr.speed = sqrtf(p->vel[0] * p->vel[0] + p->vel[1] * p->vel[1]);
        hdr.pos_x = p->pos[0];
        hdr.pos_y = p->pos[1];
        hdr.pos_z = p->pos[2];
        hdr.yaw = p->yaw;
        hdr.pitch = p->pitch;
        hdr.round_sec = h_env.round_ticks_left * CS2_DT;
        hdr.bomb_timer = h_env.bomb_timer;
        hdr.render_us = (uint32_t)((t1 - t0) * 1000.0);
        hdr.enc_us = (uint32_t)((t2 - t1) * 1000.0);

        CS2PlayExtV2 ext;
        build_ext_v2(audio, &h_env, &s->host_map, s->aa_samples, &ext);

        if (write_all(cfd, &hdr, sizeof(hdr)) != 0) break;
        if (write_all(cfd, &ext, sizeof(ext)) != 0) break;
        if (jlen > 0 && write_all(cfd, s->jpeg_buf, jlen) != 0) break;

        next_tick_ms += tick_period_ms;
        double rem = next_tick_ms - now_ms();
        if (rem > 0.5) {
            usleep((useconds_t)(rem * 1000.0));
        } else if (rem < -50.0) {
            next_tick_ms = now_ms();
        }
    }
    free(audio);
    shutdown(cfd, SHUT_RDWR);
    pthread_join(rthr, NULL);
    pthread_mutex_destroy(&si.mu);
    fprintf(stderr, "[play] client disconnected\n");
}

int main(int argc, char** argv) {
    int port = 17777;
    uint8_t init_map = 0; /* de_dust2 */
    uint8_t init_mode = 2; /* 5v5 competitive */
    int width = 960, height = 540;
    int quality = 85;
    int aa = 2; /* 2x RGSS on by default (F4 / cmd 6 toggles) */

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--map") && i + 1 < argc) {
            const char* m = argv[++i];
            for (int k = 0; k < 4; k++) if (!strcmp(m, kMaps[k])) init_map = (uint8_t)k;
        } else if (!strcmp(argv[i], "--mode") && i + 1 < argc) init_mode = (uint8_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--width") && i + 1 < argc) width = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--height") && i + 1 < argc) height = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--quality") && i + 1 < argc) quality = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--aa") && i + 1 < argc) aa = atoi(argv[++i]) >= 2 ? 2 : 1;
    }

    /* no SA_RESTART: SIGINT/SIGTERM must interrupt the blocking accept() so the server exits cleanly */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    PlayState s;
    memset(&s, 0, sizeof(s));
    s.mode = init_mode;
    s.shadows = 1;
    s.aa_samples = (uint8_t)aa;
    s.seed = 4242u;
    cudaStreamCreate(&s.stream);
    cudaMalloc(&s.d_env, sizeof(CS2EnvState));
    cudaMalloc(&s.d_act, sizeof(CS2Action));
    cudaMalloc(&s.d_rew, sizeof(float));
    cudaMalloc(&s.d_done, sizeof(uint8_t));
    if (ensure_rgb_buf(&s, width, height) != 0) {
        fprintf(stderr, "[play] failed cudaMalloc rgb\n");
        return 1;
    }
    nvjpegCreateSimple(&s.nvj);
    nvjpegEncoderStateCreate(s.nvj, &s.nvj_state, s.stream);
    nvjpegEncoderParamsCreate(s.nvj, &s.nvj_params, s.stream);
    nvjpegEncoderParamsSetQuality(s.nvj_params, quality, s.stream);
    nvjpegEncoderParamsSetSamplingFactors(s.nvj_params, NVJPEG_CSS_420, s.stream);
    s.jpeg_cap = 512 * 1024;
    s.jpeg_buf = (uint8_t*)malloc(s.jpeg_cap);

    if (load_map(&s, init_map) != 0) return 1;
    reset_match(&s);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((uint16_t)port);
    if (bind(lfd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        perror("bind");
        return 1;
    }
    listen(lfd, 4);
    fprintf(stderr, "[play] cs2_play_server V2 (CPO2) listening on 127.0.0.1:%d (map=%s mode=%u res=%dx%d Q=%d AA=%ux)\n",
            port, kMaps[s.map_id], s.mode, s.width, s.height, quality, s.aa_samples);
    fflush(stderr);

    while (!g_stop) {
        struct sockaddr_in caddr;
        socklen_t clen = sizeof(caddr);
        int cfd = accept(lfd, (struct sockaddr*)&caddr, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        handle_client(&s, cfd);
        close(cfd);
    }

    close(lfd);
    if (s.map_loaded) {
        cs2_map_free_gpu(&s.dev_map);
        cs2_map_free_host(&s.host_map);
    }
    free(s.jpeg_buf);
    nvjpegEncoderParamsDestroy(s.nvj_params);
    nvjpegEncoderStateDestroy(s.nvj_state);
    nvjpegDestroy(s.nvj);
    cudaFree(s.d_rgb);
    cudaFree(s.d_done);
    cudaFree(s.d_rew);
    cudaFree(s.d_act);
    cudaFree(s.d_env);
    cudaStreamDestroy(s.stream);
    return 0;
}
