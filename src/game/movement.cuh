#pragma once
/* Player hull helpers and Source movement physics (air-strafe, ramps, steps, duck). */
/* =========================================================================
 * Player hull helpers
 * ========================================================================= */
CS2_FN float cs2_player_height(const CS2PlayerState* p) {
    return CS2_PLAYER_STAND_H - (CS2_PLAYER_STAND_H - CS2_PLAYER_DUCK_H) * p->duck_amount;
}
CS2_FN float cs2_eye_height(const CS2PlayerState* p) {
    return CS2_EYE_STAND_Z - (CS2_EYE_STAND_Z - CS2_EYE_DUCK_Z) * p->duck_amount;
}
CS2_FN CS2V3 cs2_eye_pos_of(const CS2PlayerState* p) {
    return v3(p->pos[0], p->pos[1], p->pos[2] + cs2_eye_height(p));
}
CS2_FN uint32_t cs2_tri_phys_flags(const CS2PhysTri* t) {
    uint32_t f;
    memcpy(&f, &t->pad1, sizeof f);
    return f;
}

CS2_FN void cs2_trace_player(const CS2Map* map, CS2V3 a, CS2V3 b, float H, CS2Trace* tr) {
    float s[3] = { a.x, a.y, a.z }, e[3] = { b.x, b.y, b.z };
    float mn[3] = { -CS2_PLAYER_HALF_W, -CS2_PLAYER_HALF_W, 0.0f };
    float mx[3] = { CS2_PLAYER_HALF_W, CS2_PLAYER_HALF_W, H };
    cs2_phys_trace_bbox_ex(map, s, e, mn, mx, CS2_PHYS_NO_PLAYER_BIT, tr);
}

/* Sweep player hull against world BVH AND other alive players' solid AABBs (supports blocking + head-boosting). */
/* Compute world-space AABB of a dynamic entity (breakable or rotated hinged door). */
CS2_FN void cs2_dyn_ent_aabb(const CS2DynEntity* e, float bmin[3], float bmax[3]) {
    float s, c;
    cs2_sincosf(e->cur_yaw * CS2_DEG2RAD, &s, &c);
    float xs[2] = { e->local_min[0], e->local_max[0] };
    float ys[2] = { e->local_min[1], e->local_max[1] };
    bmin[0] = bmin[1] = 1.0e30f;
    bmax[0] = bmax[1] = -1.0e30f;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            float wx = e->pivot[0] + c * xs[ix] - s * ys[iy];
            float wy = e->pivot[1] + s * xs[ix] + c * ys[iy];
            if (wx < bmin[0]) bmin[0] = wx;
            if (wx > bmax[0]) bmax[0] = wx;
            if (wy < bmin[1]) bmin[1] = wy;
            if (wy > bmax[1]) bmax[1] = wy;
        }
    }
    bmin[2] = e->pivot[2] + e->local_min[2];
    bmax[2] = e->pivot[2] + e->local_max[2];
}

/* Ray vs oriented dynamic entity (rotated around Z at pivot). Returns 1 on hit with t in [0, tmax). */
CS2_FN int cs2_ray_dyn_ent(const CS2DynEntity* e, CS2V3 o, CS2V3 d, float tmax, float* t_out) {
    if (!e->active || e->broken) return 0;
    float s, c;
    cs2_sincosf(-e->cur_yaw * CS2_DEG2RAD, &s, &c);
    float rx = o.x - e->pivot[0], ry = o.y - e->pivot[1], rz = o.z - e->pivot[2];
    float lo[3] = { c * rx - s * ry, s * rx + c * ry, rz };
    float ld[3] = { c * d.x - s * d.y, s * d.x + c * d.y, d.z };
    float tmin = 0.0f, tfar = tmax;
    for (int ax = 0; ax < 3; ++ax) {
        if (fabsf(ld[ax]) < 1.0e-8f) {
            if (lo[ax] < e->local_min[ax] || lo[ax] > e->local_max[ax]) return 0;
        } else {
            float inv = 1.0f / ld[ax];
            float t0 = (e->local_min[ax] - lo[ax]) * inv;
            float t1 = (e->local_max[ax] - lo[ax]) * inv;
            if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
            if (t0 > tmin) tmin = t0;
            if (t1 < tfar) tfar = t1;
            if (tmin > tfar) return 0;
        }
    }
    if (tmin < 0.0f || tmin >= tmax) return 0;
    *t_out = tmin;
    return 1;
}

CS2_NOINLINE void cs2_trace_player_ex(const CS2Map* map, const CS2EnvState* env, int self_idx,
                                      CS2V3 a, CS2V3 b, float H, CS2Trace* tr) {
    cs2_trace_player(map, a, b, H, tr);
    if (!env) return;
    CS2V3 d = v3_sub(b, a);
    if (d.x == 0.0f && d.y == 0.0f && d.z == 0.0f) return;
    const float w2 = 2.0f * CS2_PLAYER_HALF_W;
    int self_team = (self_idx >= 0 && self_idx < env->num_players) ? env->players[self_idx].team : -1;
    for (int j = 0; j < env->num_players; ++j) {
        if (j == self_idx) continue;
        const CS2PlayerState* q = &env->players[j];
        if (!q->alive) continue;
        if (env->no_solid_teammates && self_team >= 0 && q->team == self_team) continue;
        float hq = cs2_player_height(q);
        float bmin[3] = { q->pos[0] - w2, q->pos[1] - w2, q->pos[2] - H };
        float bmax[3] = { q->pos[0] + w2, q->pos[1] + w2, q->pos[2] + hq };
        /* Skip if already overlapping at start so players never weld together on spawn/clip */
        if (a.x > bmin[0] && a.x < bmax[0] && a.y > bmin[1] && a.y < bmax[1] && a.z > bmin[2] && a.z < bmax[2])
            continue;
        float tmin = 0.0f, tmax = tr->fraction;
        int hit_axis = -1;
        float hit_sign = 0.0f;
        float av[3] = { a.x, a.y, a.z };
        float dv[3] = { d.x, d.y, d.z };
        int miss = 0;
        for (int ax = 0; ax < 3; ++ax) {
            if (fabsf(dv[ax]) < 1e-8f) {
                if (av[ax] <= bmin[ax] || av[ax] >= bmax[ax]) { miss = 1; break; }
            } else {
                float inv = 1.0f / dv[ax];
                float t0 = (bmin[ax] - av[ax]) * inv;
                float t1 = (bmax[ax] - av[ax]) * inv;
                float sgn = -1.0f;
                if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; sgn = 1.0f; }
                if (t0 > tmin) { tmin = t0; hit_axis = ax; hit_sign = sgn; }
                if (t1 < tmax) tmax = t1;
                if (tmin > tmax) { miss = 1; break; }
            }
        }
        if (miss || hit_axis < 0 || tmin < 0.0f || tmin >= tr->fraction) continue;
        float frac = tmin - CS2_DIST_EPS / fmaxf(fabsf(dv[hit_axis]), 1.0f);
        if (frac < 0.0f) frac = 0.0f;
        if (frac < tr->fraction) {
            tr->fraction = frac;
            v3_st(tr->endpos, v3_add(a, v3_scale(d, frac)));
            tr->normal[0] = (hit_axis == 0) ? hit_sign : 0.0f;
            tr->normal[1] = (hit_axis == 1) ? hit_sign : 0.0f;
            tr->normal[2] = (hit_axis == 2) ? hit_sign : 0.0f;
            tr->surf = CS2_SURF_CLIP;
            tr->hit = 1;
            tr->startsolid = 0;
        }
    }
    /* Solid dynamic map entities (breakable vents/glass + rotating hinged doors) */
    for (int k = 0; k < (int)env->num_dyn_ents && k < CS2_MAX_DYN_ENTS; ++k) {
        const CS2DynEntity* e = &env->dyn_ents[k];
        if (!e->active || e->broken) continue;
        float ebmin[3], ebmax[3];
        cs2_dyn_ent_aabb(e, ebmin, ebmax);
        float bmin[3] = { ebmin[0] - CS2_PLAYER_HALF_W, ebmin[1] - CS2_PLAYER_HALF_W, ebmin[2] - H };
        float bmax[3] = { ebmax[0] + CS2_PLAYER_HALF_W, ebmax[1] + CS2_PLAYER_HALF_W, ebmax[2] };
        if (a.x > bmin[0] && a.x < bmax[0] && a.y > bmin[1] && a.y < bmax[1] && a.z > bmin[2] && a.z < bmax[2])
            continue;
        float tmin = 0.0f, tmax = tr->fraction;
        int hit_axis = -1;
        float hit_sign = 0.0f;
        float av[3] = { a.x, a.y, a.z };
        float dv[3] = { d.x, d.y, d.z };
        int miss = 0;
        for (int ax = 0; ax < 3; ++ax) {
            if (fabsf(dv[ax]) < 1e-8f) {
                if (av[ax] <= bmin[ax] || av[ax] >= bmax[ax]) { miss = 1; break; }
            } else {
                float inv = 1.0f / dv[ax];
                float t0 = (bmin[ax] - av[ax]) * inv;
                float t1 = (bmax[ax] - av[ax]) * inv;
                float sgn = -1.0f;
                if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; sgn = 1.0f; }
                if (t0 > tmin) { tmin = t0; hit_axis = ax; hit_sign = sgn; }
                if (t1 < tmax) tmax = t1;
                if (tmin > tmax) { miss = 1; break; }
            }
        }
        if (miss || hit_axis < 0 || tmin < 0.0f || tmin >= tr->fraction) continue;
        float frac = tmin - CS2_DIST_EPS / fmaxf(fabsf(dv[hit_axis]), 1.0f);
        if (frac < 0.0f) frac = 0.0f;
        if (frac < tr->fraction) {
            tr->fraction = frac;
            v3_st(tr->endpos, v3_add(a, v3_scale(d, frac)));
            tr->normal[0] = (hit_axis == 0) ? hit_sign : 0.0f;
            tr->normal[1] = (hit_axis == 1) ? hit_sign : 0.0f;
            tr->normal[2] = (hit_axis == 2) ? hit_sign : 0.0f;
            tr->hit = 1;
        }
    }
}

/* Probe for a climbable CS2_PHYS_FLAG_LADDER surface within 2.5 in of the player hull. */
CS2_NOINLINE int cs2_ladder_probe(const CS2Map* map, CS2V3 pos, float H, CS2V3* lad_normal) {
    if (map->hdr.num_phys_nodes == 0) return 0;
    const CS2BVHNode* nodes = map->phys_nodes;
    const CS2PhysTri* tris = map->phys_tris;
    CS2V3 h = v3(CS2_PLAYER_HALF_W + 2.5f, CS2_PLAYER_HALF_W + 2.5f, H * 0.5f);
    CS2V3 c = v3(pos.x, pos.y, pos.z + H * 0.5f);
    int stack[CS2_BVH_STACK];
    int sp = 0;
    stack[sp++] = 0;
    int found = 0;
    CS2V3 nsum = v3(0.0f, 0.0f, 0.0f);
    while (sp > 0) {
        const CS2BVHNode ndv = cs2_ld_node(&nodes[stack[--sp]]);
        const CS2BVHNode* nd = &ndv;
        if (c.x + h.x < nd->bmin[0] || c.x - h.x > nd->bmax[0] ||
            c.y + h.y < nd->bmin[1] || c.y - h.y > nd->bmax[1] ||
            c.z + h.z < nd->bmin[2] || c.z - h.z > nd->bmax[2]) continue;
        if (nd->count > 0) {
            int first = -(nd->left_first + 1);
            for (int k = 0; k < nd->count; ++k) {
                CS2PhysTri tv = cs2_ld_tri(&tris[first + k]);
                if (!(cs2_tri_phys_flags(&tv) & CS2_PHYS_LADDER_BIT)) continue;
                if (fabsf(tv.normal[2]) > 0.7f) continue; /* skip top/bottom caps */
                if (cs2_box_tri_overlap(&tv, c, h)) {
                    /* Orient normal toward the player center */
                    CS2V3 n = v3(tv.normal[0], tv.normal[1], 0.0f);
                    float nl = v3_len(n);
                    if (nl > 1e-4f) {
                        n = v3_scale(n, 1.0f / nl);
                        CS2V3 tri_c = v3(tv.v0[0] + (tv.e1[0] + tv.e2[0]) * 0.3333333f,
                                         tv.v0[1] + (tv.e1[1] + tv.e2[1]) * 0.3333333f, 0.0f);
                        CS2V3 to_p = v3(pos.x - tri_c.x, pos.y - tri_c.y, 0.0f);
                        if (v3_dot(n, to_p) < 0.0f) n = v3_scale(n, -1.0f);
                        nsum = v3_add(nsum, n);
                        found = 1;
                    }
                }
            }
        } else if (sp + 2 <= CS2_BVH_STACK) {
            stack[sp++] = nd->left_first + 1;
            stack[sp++] = nd->left_first;
        }
    }
    if (!found) return 0;
    float nl = v3_len(nsum);
    if (nl < 1e-4f) return 0;
    *lad_normal = v3_scale(nsum, 1.0f / nl);
    return 1;
}
CS2_FN int cs2_player_overlaps(const CS2Map* map, CS2V3 pos, float H) {
    float p[3] = { pos.x, pos.y, pos.z };
    float mn[3] = { -CS2_PLAYER_HALF_W, -CS2_PLAYER_HALF_W, 0.0f };
    float mx[3] = { CS2_PLAYER_HALF_W, CS2_PLAYER_HALF_W, H };
    return cs2_phys_box_overlaps(map, p, mn, mx);
}

/* =========================================================================
 * Source movement primitives
 * ========================================================================= */
CS2_FN void cs2_clip_velocity(CS2V3 in, CS2V3 n, CS2V3* out, float overbounce) {
    float backoff = v3_dot(in, n) * overbounce;
    CS2V3 o = v3_sub(in, v3_scale(n, backoff));
    float adjust = v3_dot(o, n);
    if (adjust < 0.0f) o = v3_sub(o, v3_scale(n, adjust));
    *out = o;
}

/* Valve CCSPlayer_MovementServices::Friction (libserver.so @ 0x1589fe0):
 * 2D horizontal speed, returns excess friction drop (mv+0x124) deducted in Accelerate. */
CS2_FN float cs2_friction_ex(CS2V3* vel, float surf_friction) {
    float speed = sqrtf(vel->x * vel->x + vel->y * vel->y);
    if (speed < 0.1f) return 0.0f;
    float control = speed < CS2_STOPSPEED ? CS2_STOPSPEED : speed;
    float drop = control * CS2_FRICTION * surf_friction * CS2_DT;
    float newspeed = speed - drop;
    float excess = 0.0f;
    if (newspeed < 0.0f) {
        excess = -newspeed;
        newspeed = 0.0f;
    }
    if (newspeed != speed) {
        float s = newspeed / speed;
        vel->x *= s;
        vel->y *= s;
        vel->z *= s;
    }
    return excess;
}

CS2_FN void cs2_friction(CS2V3* vel) {
    (void)cs2_friction_ex(vel, 1.0f);
}

/* Valve CCSPlayer_MovementServices::Accelerate (libserver.so @ 0x158a450):
 * sv_accelerate_use_weapon_speed + duck 0.34 + walk smooth ramp + excess friction deduction. */
CS2_FN void cs2_accelerate_ex(CS2V3* vel, CS2V3 wishdir, float wishspeed, float accel,
                              float wpn_maxspeed, float surf_friction, float excess_drop,
                              int is_ducking, int is_walking) {
    float cur = v3_dot(*vel, wishdir);
    float add = wishspeed - cur;
    if (add <= 0.0f) return;

    float accel_base = wishspeed > 250.0f ? wishspeed : 250.0f;
    float wpn_ratio = wpn_maxspeed * (1.0f / 250.0f);
    if (wpn_ratio > 1.0f) wpn_ratio = 1.0f;
    float speed_scale = (is_ducking || is_walking) ? 1.0f : wpn_ratio;
    float accel_cap = wpn_ratio * accel_base;
    if (is_ducking) {
        accel_cap *= CS2_DUCK_SPEED_FACTOR;
        if (speed_scale > CS2_DUCK_SPEED_FACTOR) speed_scale = CS2_DUCK_SPEED_FACTOR;
    }
    float accel_vel = speed_scale * accel_base;

    float eff_accel = accel;
    if (is_walking && !is_ducking) {
        float walk_lim = accel_cap * CS2_WALK_SPEED_FACTOR;
        float cs_pos = cur > 0.0f ? cur : 0.0f;
        float thresh = walk_lim - 5.0f;
        if (cs_pos > thresh) {
            float num = cs_pos - thresh; if (num < 0.0f) num = 0.0f;
            float den = walk_lim - thresh; if (den < 1e-6f) den = 1e-6f;
            float frac = cs2_clampf(1.0f - num / den, 0.0f, 1.0f);
            eff_accel *= frac;
        }
    }

    float acc = accel_vel * eff_accel * surf_friction - excess_drop * (1.0f / CS2_DT);
    if (acc <= 0.0f) return;
    float accelspeed = acc * CS2_DT;
    if (accelspeed > add) accelspeed = add;
    vel->x += wishdir.x * accelspeed;
    vel->y += wishdir.y * accelspeed;
    vel->z += wishdir.z * accelspeed;
}

CS2_FN void cs2_accelerate(CS2V3* vel, CS2V3 wishdir, float wishspeed, float accel) {
    cs2_accelerate_ex(vel, wishdir, wishspeed, accel, wishspeed, 1.0f, 0.0f, 0, 0);
}

CS2_FN void cs2_air_accelerate(CS2V3* vel, CS2V3 wishdir, float wishspeed, float accel) {
    float wishspd = wishspeed > 30.0f ? 30.0f : wishspeed;
    float cur = v3_dot(*vel, wishdir);
    float add = wishspd - cur;
    if (add <= 0.0f) return;
    float acc = accel * wishspeed * CS2_DT;
    if (acc > add) acc = add;
    *vel = v3_add(*vel, v3_scale(wishdir, acc));
}

/* Source TryPlayerMove: up to 4 bumps, 5 clip planes, crease projection. */
CS2_NOINLINE int cs2_try_player_move_ex(const CS2Map* map, const CS2EnvState* env, int self_idx,
                                        CS2V3* pos, CS2V3* vel, float H, int on_ground) {
    CS2V3 planes[5];
    int numplanes = 0, blocked = 0;
    CS2V3 primal = *vel, original = *vel;
    float time_left = CS2_DT;
    for (int bump = 0; bump < 4; ++bump) {
        if (vel->x == 0.0f && vel->y == 0.0f && vel->z == 0.0f) break;
        CS2V3 end = v3_add(*pos, v3_scale(*vel, time_left));
        CS2Trace tr;
        cs2_trace_player_ex(map, env, self_idx, *pos, end, H, &tr);
        if (tr.fraction > 0.0f) { *pos = v3_ld(tr.endpos); original = *vel; numplanes = 0; }
        if (tr.fraction == 1.0f) break;
        if (tr.normal[2] > CS2_SLOPE_MIN_NZ) blocked |= 1;
        if (tr.normal[2] == 0.0f) blocked |= 2;
        time_left -= time_left * tr.fraction;
        if (numplanes >= 5) { *vel = v3(0.0f, 0.0f, 0.0f); break; }
        planes[numplanes++] = v3_ld(tr.normal);
        if (numplanes == 1 && !on_ground) {
            CS2V3 nv;
            cs2_clip_velocity(original, planes[0], &nv, 1.0f);
            *vel = nv; original = nv;
        } else {
            int i;
            for (i = 0; i < numplanes; ++i) {
                cs2_clip_velocity(original, planes[i], vel, 1.0f);
                int j;
                for (j = 0; j < numplanes; ++j)
                    if (j != i && v3_dot(*vel, planes[j]) < 0.0f) break;
                if (j == numplanes) break;
            }
            if (i == numplanes) {
                if (numplanes != 2) { *vel = v3(0.0f, 0.0f, 0.0f); break; }
                CS2V3 dir = v3_norm(v3_cross(planes[0], planes[1]));
                *vel = v3_scale(dir, v3_dot(dir, *vel));
            }
            if (v3_dot(*vel, primal) <= 0.0f) { *vel = v3(0.0f, 0.0f, 0.0f); break; }
        }
    }
    return blocked;
}

CS2_FN int cs2_try_player_move(const CS2Map* map, CS2V3* pos, CS2V3* vel, float H, int on_ground) {
    return cs2_try_player_move_ex(map, 0, -1, pos, vel, H, on_ground);
}

CS2_FN void cs2_stay_on_ground_ex(const CS2Map* map, const CS2EnvState* env, int self_idx, CS2V3* pos, float H) {
    CS2Trace tr;
    cs2_trace_player_ex(map, env, self_idx, *pos, v3_add(*pos, v3(0.0f, 0.0f, 2.0f)), H, &tr);
    CS2V3 start = v3_ld(tr.endpos);
    CS2V3 end = v3_sub(*pos, v3(0.0f, 0.0f, CS2_STEP_SIZE));
    cs2_trace_player_ex(map, env, self_idx, start, end, H, &tr);
    if (tr.fraction > 0.0f && tr.fraction < 1.0f && !tr.startsolid && tr.normal[2] >= CS2_SLOPE_MIN_NZ) {
        if (fabsf(pos->z - tr.endpos[2]) > 0.5f * CS2_DIST_EPS) *pos = v3_ld(tr.endpos);
    }
}

/* Source StepMove: slide normally, or step up 18, slide, step down; keep farther. */
CS2_NOINLINE void cs2_step_move_ex(const CS2Map* map, const CS2EnvState* env, int self_idx, CS2V3* pos, CS2V3* vel, float H) {
    CS2V3 pos0 = *pos, vel0 = *vel;
    CS2V3 pd = pos0, vd = vel0;
    cs2_try_player_move_ex(map, env, self_idx, &pd, &vd, H, 1);

    CS2Trace tr;
    cs2_trace_player_ex(map, env, self_idx, pos0, v3_add(pos0, v3(0.0f, 0.0f, CS2_STEP_SIZE)), H, &tr);
    CS2V3 pu = tr.startsolid ? pos0 : v3_ld(tr.endpos);
    CS2V3 vu = vel0;
    cs2_try_player_move_ex(map, env, self_idx, &pu, &vu, H, 1);
    cs2_trace_player_ex(map, env, self_idx, pu, v3_sub(pu, v3(0.0f, 0.0f, CS2_STEP_SIZE)), H, &tr);
    if (tr.startsolid || (tr.hit && tr.normal[2] < CS2_SLOPE_MIN_NZ)) { *pos = pd; *vel = vd; return; }
    pu = v3_ld(tr.endpos);
    float dd = (pd.x - pos0.x) * (pd.x - pos0.x) + (pd.y - pos0.y) * (pd.y - pos0.y);
    float du = (pu.x - pos0.x) * (pu.x - pos0.x) + (pu.y - pos0.y) * (pu.y - pos0.y);
    if (dd >= du - 1.0e-4f) { *pos = pd; *vel = vd; }
    else { *pos = pu; *vel = vu; vel->z = vd.z; }
}

CS2_FN float cs2_weapon_base_max_speed(const CS2PlayerState* p) {
    if (p->maxspeed_override > 1.0f) return p->maxspeed_override;
    const CS2WeaponSpec* w = cs2_weapon_spec(p->weapon_id);
    if (p->scoped && (w->flags & (CS2_WPNF_ZOOM1 | CS2_WPNF_ZOOM2)) && w->max_speed_alt > 1.0f)
        return w->max_speed_alt;
    return w->max_speed;
}

CS2_FN float cs2_player_max_speed(const CS2PlayerState* p, uint32_t buttons) {
    float ms = cs2_weapon_base_max_speed(p);
    int is_duck = ((buttons & CS2_BTN_DUCK) || p->ducking || (p->flags & CS2_FL_DUCKING)) ? 1 : 0;
    if ((buttons & CS2_BTN_WALK) && !is_duck) ms = ms * CS2_WALK_SPEED_FACTOR;
    if (p->duck_amount > 0.0f) {
        float duck_f = 1.0f - (1.0f - CS2_DUCK_SPEED_FACTOR) * p->duck_amount;
        ms = ms * duck_f;
    }
    return ms;
}

CS2_FN void cs2_wish(const CS2PlayerState* p, const CS2Action* a, float maxspeed, CS2V3* wishdir, float* wishspeed) {
    CS2V3 f, r;
    cs2_angle_vectors(p->yaw, 0.0f, &f, &r, 0);
    float fm = cs2_clampf(a->move_fwd, -1.0f, 1.0f) * maxspeed;
    float sm = cs2_clampf(a->move_right, -1.0f, 1.0f) * maxspeed;
    CS2V3 wv = v3(f.x * fm + r.x * sm, f.y * fm + r.y * sm, 0.0f);
    float ws = v3_len(wv);
    *wishdir = ws > 0.0f ? v3_scale(wv, 1.0f / ws) : v3(0.0f, 0.0f, 0.0f);
    if (ws > maxspeed) ws = maxspeed;
    *wishspeed = ws;
}

/* Valve CCSPlayer_MovementServices::WalkMove (libserver.so @ 0x15d3cb0):
 * Friction + Accelerate + maxspeed clamp + trapezoidal 0.5*(vel_old + vel_new)*dt integration. */
CS2_NOINLINE void cs2_walk_move_ex(const CS2Map* map, const CS2EnvState* env, int self_idx,
                                   CS2PlayerState* p, CS2V3* pos, CS2V3* vel,
                                   CS2V3 wishdir, float wishspeed, float maxspeed,
                                   float wpn_maxspeed, float surf_friction, float excess_drop,
                                   CS2V3 vel_before, uint32_t buttons, float H) {
    int is_duck = ((buttons & CS2_BTN_DUCK) || p->ducking || (p->flags & CS2_FL_DUCKING)) ? 1 : 0;
    int is_walk = (!is_duck && (buttons & CS2_BTN_WALK)) ? 1 : 0;
    vel->z = 0.0f;
    cs2_accelerate_ex(vel, wishdir, wishspeed, CS2_ACCELERATE, wpn_maxspeed, surf_friction,
                      excess_drop, is_duck, is_walk);
    vel->z = 0.0f;

    float spd = sqrtf(vel->x * vel->x + vel->y * vel->y);
    if (spd > maxspeed && maxspeed > 1.0f) {
        float s = maxspeed / spd;
        vel->x *= s;
        vel->y *= s;
        spd = maxspeed;
    }

    /* Valve CS2 exact trapezoidal midpoint velocity for position sweep (L_15d40e2) */
    CS2V3 step_vel = v3(0.5f * (vel_before.x + vel->x), 0.5f * (vel_before.y + vel->y), 0.0f);
    float step_spd = sqrtf(step_vel.x * step_vel.x + step_vel.y * step_vel.y);
    if (step_spd < 1.0f && spd < 1.0f) {
        *vel = v3(0.0f, 0.0f, 0.0f);
        return;
    }

    CS2V3 dest = v3(pos->x + step_vel.x * CS2_DT, pos->y + step_vel.y * CS2_DT, pos->z);
    CS2Trace tr;
    cs2_trace_player_ex(map, env, self_idx, *pos, dest, H, &tr);
    if (tr.fraction == 1.0f) {
        *pos = v3_ld(tr.endpos);
        cs2_stay_on_ground_ex(map, env, self_idx, pos, H);
        return;
    }
    CS2V3 sv = step_vel;
    cs2_step_move_ex(map, env, self_idx, pos, &sv, H);
    /* If wall/obstacle clipped step_vel, also clip vel along the same obstruction */
    float sv_l = sqrtf(sv.x * sv.x + sv.y * sv.y);
    if (step_spd > 1e-4f && sv_l < step_spd * 0.999f) {
        /* Re-clip vel against the blocking plane if step_move redirected velocity */
        float dot_dir = (sv.x * vel->x + sv.y * vel->y);
        if (sv_l < 1e-3f) { vel->x = 0.0f; vel->y = 0.0f; }
        else if (dot_dir >= 0.0f) {
            float inv = 1.0f / sv_l;
            float proj = (vel->x * sv.x + vel->y * sv.y) * inv;
            vel->x = sv.x * inv * proj;
            vel->y = sv.y * inv * proj;
        } else {
            vel->x = sv.x; vel->y = sv.y;
        }
    }
    cs2_stay_on_ground_ex(map, env, self_idx, pos, H);
}

/* CategorizePosition: on ground if a walkable plane (or teammate head) is within 2 u below. */
CS2_FN int cs2_categorize_snap_ex(const CS2Map* map, const CS2EnvState* env, int self_idx,
                                  CS2V3* pos, CS2V3 vel, float H) {
    if (vel.z > CS2_NON_JUMP_VELOCITY) return 0;
    CS2Trace tr;
    cs2_trace_player_ex(map, env, self_idx, *pos, v3_sub(*pos, v3(0.0f, 0.0f, 2.0f)), H, &tr);
    if (!(tr.hit && tr.normal[2] >= CS2_SLOPE_MIN_NZ)) return 0;
    if (!tr.startsolid && tr.fraction > 0.0f) *pos = v3_ld(tr.endpos);
    return 1;
}
CS2_FN int cs2_categorize_snap(const CS2Map* map, CS2V3* pos, CS2V3 vel, float H) {
    return cs2_categorize_snap_ex(map, 0, -1, pos, vel, H);
}
CS2_FN int cs2_categorize(const CS2Map* map, CS2V3 pos, CS2V3 vel, float H) {
    return cs2_categorize_snap_ex(map, 0, -1, &pos, vel, H);
}

/* Exact Valve CS2 Duck (libserver.so @ 0x15a1110 + 0x15a1670):
 * - m_flDuckSpeed starts at 8.0, drops by 2.0 on crouch toggle (clamped >= 1.5), recovers +3.0/s.
 * - Ground: duck down at duck_speed * 0.8 /s, unduck up at duck_speed * 1.0 /s.
 * - Air: instant snap duck_amount -> 1.0 (tuck +9.0 in) or 0.0 (extend -9.0 in). */
CS2_FN void cs2_duck(const CS2Map* map, CS2PlayerState* p, CS2V3* pos, uint32_t buttons, int on_ground) {
    if (p->duck_speed <= 0.0f) p->duck_speed = 8.0f;
    uint8_t want = (buttons & CS2_BTN_DUCK) ? 1u : 0u;
    if (want != p->desires_duck) {
        p->desires_duck = want;
        p->duck_speed = fmaxf(1.5f, p->duck_speed - 2.0f);
    }
    p->duck_speed = fminf(8.0f, p->duck_speed + 3.0f * CS2_DT);

    if (!on_ground) {
        if (want && p->duck_amount < 1.0f) {
            CS2V3 np = v3(pos->x, pos->y, pos->z + 9.0f * (1.0f - p->duck_amount));
            if (!cs2_player_overlaps(map, np, CS2_PLAYER_DUCK_H)) *pos = np;
            p->duck_amount = 1.0f;
            p->ducked = 1u;
            p->ducking = 0u;
        } else if (!want && p->duck_amount > 0.0f) {
            CS2V3 np = v3(pos->x, pos->y, pos->z - 9.0f * p->duck_amount);
            if (!cs2_player_overlaps(map, np, CS2_PLAYER_STAND_H)) {
                *pos = np;
                p->duck_amount = 0.0f;
                p->ducked = 0u;
                p->ducking = 0u;
            }
        }
        return;
    }

    float target = want ? 1.0f : 0.0f;
    float d0 = p->duck_amount;
    if (d0 == target) { p->ducking = 0u; p->ducked = want; return; }
    float rate = (d0 < target) ? (p->duck_speed * 0.8f) : (p->duck_speed * 1.0f);
    float d1 = (d0 < target) ? fminf(1.0f, d0 + rate * CS2_DT) : fmaxf(0.0f, d0 - rate * CS2_DT);
    float h1 = CS2_PLAYER_STAND_H - (CS2_PLAYER_STAND_H - CS2_PLAYER_DUCK_H) * d1;
    if (d1 < d0 && cs2_player_overlaps(map, *pos, h1)) return;
    p->duck_amount = d1;
    p->ducking = (d1 != target) ? 1u : 0u;
    p->ducked = (d1 >= 0.75f) ? 1u : 0u;
}

CS2_FN void cs2_apply_look(CS2PlayerState* p, float delta_yaw, float delta_pitch) {
    p->yaw = cs2_wrap180(p->yaw - delta_yaw);
    p->pitch = cs2_clampf(p->pitch + delta_pitch, -89.0f, 89.0f);
}

/* Full 64 Hz Source/CS2 player movement tick with ladder climbing and optional player-player solid collision. */
CS2_NOINLINE int cs2_player_move_ex(CS2PlayerState* p, const CS2Action* act, const CS2Map* map,
                                    const CS2EnvState* env, int self_idx) {
    if (!p->alive) return 0;
    uint32_t btn = act->buttons;
    int on_ground = (p->flags & CS2_FL_ONGROUND) ? 1 : 0;
    CS2V3 pos = v3_ld(p->pos), vel = v3_ld(p->vel);
    float fall_vel = on_ground ? 0.0f : -vel.z;
    int frozen = (p->flags & (CS2_FL_PLANTING | CS2_FL_DEFUSING)) ? 1 : 0;

    cs2_duck(map, p, &pos, btn, on_ground);
    float H = cs2_player_height(p);
    if (p->duck_amount > 0.5f) p->flags |= CS2_FL_DUCKING; else p->flags &= ~CS2_FL_DUCKING;

    /* Rubikon startsolid depenetration: only nudge tiny sub-inch overlaps if deeply stuck */
    {
        CS2Trace str;
        cs2_trace_player(map, pos, pos, H, &str);
        if (str.startsolid) {
            const float offs[3] = { 0.0625f, 0.25f, 0.75f };
            const float dirs[6][3] = { {0,0,1}, {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,-1} };
            int fixed = 0;
            for (int oi = 0; oi < 3 && !fixed; ++oi) {
                for (int di = 0; di < 6; ++di) {
                    CS2V3 cand = v3(pos.x + dirs[di][0] * offs[oi], pos.y + dirs[di][1] * offs[oi], pos.z + dirs[di][2] * offs[oi]);
                    CS2Trace ctr; cs2_trace_player(map, cand, cand, H, &ctr);
                    if (!ctr.startsolid) { pos = cand; fixed = 1; break; }
                }
            }
        }
    }

    /* Source 2 LadderMove: engage when hull touches a CS2_PHYS_FLAG_LADDER brush */
    CS2V3 lad_n = v3(0.0f, 0.0f, 0.0f);
    int on_ladder = (!frozen && cs2_ladder_probe(map, pos, H, &lad_n)) ? 1 : 0;
    if (on_ladder) {
        if ((btn & CS2_BTN_JUMP) && !(p->flags & CS2_FLI_JUMP_HELD)) {
            p->flags |= CS2_FLI_JUMP_HELD;
            p->flags &= ~(CS2_FL_ONLADDER | CS2_FL_ONGROUND);
            vel = v3(lad_n.x * CS2_LADDER_JUMP_VEL, lad_n.y * CS2_LADDER_JUMP_VEL, 120.0f);
            cs2_try_player_move_ex(map, env, self_idx, &pos, &vel, H, 0);
            v3_st(p->pos, pos);
            v3_st(p->vel, vel);
            return 0;
        }
        if (btn & CS2_BTN_JUMP) p->flags |= CS2_FLI_JUMP_HELD; else p->flags &= ~CS2_FLI_JUMP_HELD;
        CS2V3 f, r;
        cs2_angle_vectors(p->yaw, p->pitch, &f, &r, 0);
        float lspd = CS2_LADDER_SPEED;
        if (btn & CS2_BTN_WALK) lspd = lspd * CS2_WALK_SPEED_FACTOR;
        if (p->duck_amount > 0.5f) lspd = lspd * CS2_DUCK_SPEED_FACTOR;
        float fm = cs2_clampf(act->move_fwd, -1.0f, 1.0f) * lspd;
        float sm = cs2_clampf(act->move_right, -1.0f, 1.0f) * lspd;
        CS2V3 wish = v3(f.x * fm + r.x * sm, f.y * fm + r.y * sm, f.z * fm);
        float normal_comp = v3_dot(wish, lad_n);
        CS2V3 perp = v3_scale(lad_n, normal_comp);
        CS2V3 lateral = v3_sub(wish, perp);
        CS2V3 cross = v3_cross(v3(0.0f, 0.0f, 1.0f), lad_n);
        CS2V3 up_lad = v3_cross(lad_n, cross); /* points straight +Z for vertical ladders */
        vel = v3_add(lateral, v3_scale(up_lad, -normal_comp));
        /* If standing at the base and pressing away from ladder, dismount cleanly to ground */
        if (on_ground && normal_comp > 20.0f && vel.z <= 0.0f) {
            on_ladder = 0;
        } else {
            /* Valve LadderMove (0x15ab8d0) does NOT add artificial inward pull velocity */
            cs2_try_player_move_ex(map, env, self_idx, &pos, &vel, H, 0);
            p->flags |= CS2_FL_ONLADDER;
            p->flags &= ~CS2_FL_ONGROUND;
            v3_st(p->pos, pos);
            v3_st(p->vel, vel);
            return 0;
        }
    }
    p->flags &= ~CS2_FL_ONLADDER;

    /* StartGravity */
    vel.z -= CS2_GRAVITY * 0.5f * CS2_DT;

    /* CheckJumpButton (Valve 0x15a85b0: 1.1x maxspeed bhop cap, 1 - stamina/100 jump scale) */
    float sf = (p->surface_friction > 0.0f) ? p->surface_friction : 1.0f;
    if ((btn & CS2_BTN_JUMP) && !(p->flags & CS2_FLI_JUMP_HELD) && on_ground && !frozen) {
        float bhop_cap = 1.1f * cs2_player_max_speed(p, btn);
        float hspd = sqrtf(vel.x * vel.x + vel.y * vel.y);
        if (hspd > bhop_cap && bhop_cap > 1.0f) {
            float s = bhop_cap / hspd;
            vel.x *= s; vel.y *= s;
        }
        float vz = CS2_JUMP_IMPULSE;
        if (p->stamina > 0.0f) vz = vz * fmaxf(0.0f, 1.0f - p->stamina * 0.01f);
        vel.z = vz;
        /* Valve CS2 ModernJump (default sv_legacy_jump 0): jump does NOT add legacy stamina */
        on_ground = 0;
        vel.z -= CS2_GRAVITY * 0.5f * CS2_DT; /* FinishGravity inside CheckJumpButton */
    }
    if (btn & CS2_BTN_JUMP) p->flags |= CS2_FLI_JUMP_HELD; else p->flags &= ~CS2_FLI_JUMP_HELD;

    CS2V3 vel_before = vel;
    float excess_drop = 0.0f;
    if (on_ground) { vel.z = 0.0f; vel_before.z = 0.0f; excess_drop = cs2_friction_ex(&vel, sf); }

    vel.x = cs2_clampf(vel.x, -CS2_MAX_VELOCITY, CS2_MAX_VELOCITY);
    vel.y = cs2_clampf(vel.y, -CS2_MAX_VELOCITY, CS2_MAX_VELOCITY);
    vel.z = cs2_clampf(vel.z, -CS2_MAX_VELOCITY, CS2_MAX_VELOCITY);

    CS2V3 wishdir; float wishspeed;
    CS2Action a = *act;
    if (frozen) { a.move_fwd = 0.0f; a.move_right = 0.0f; }
    float wpn_maxspeed = cs2_weapon_base_max_speed(p);
    float maxspeed = cs2_player_max_speed(p, btn);
    if (on_ground) {
        maxspeed = maxspeed * p->vel_modifier; /* Valve 0x15a1670: tagging */
        if (p->stamina > 0.0f) {
            float r = fmaxf(0.0f, 1.0f - p->stamina * 0.01f);
            maxspeed = maxspeed * (r * r); /* Valve 0x15a1670: (1 - stamina/100)^2 */
        }
        /* Valve CCSPlayerModernJump::ApplyLandingPenalty (libserver.so @ 0x1582e30) */
        if (p->last_land_vz < -1.0f && p->sim_tick >= p->last_land_tick) {
            float base = 1.0f + 0.0005f * p->last_land_vz;
            float pen_sq = (base < 0.2f) ? 0.04f : (fminf(1.0f, base) * fminf(1.0f, base));
            float elapsed = (float)(p->sim_tick - p->last_land_tick) * CS2_DT;
            float lscale = fminf(1.0f, pen_sq + elapsed * 1.1111894f);
            maxspeed = maxspeed * lscale;
        }
    }
    cs2_wish(p, &a, maxspeed, &wishdir, &wishspeed);
    /* Valve CS2 sub-tick input transition (when in (0,1)): accelerate only for (1 - when) * dt */
    float sub_scale = (a.subtick_when > 0.0f && a.subtick_when < 1.0f) ? (1.0f - a.subtick_when) : 1.0f;
    if (on_ground) {
        if (sub_scale < 1.0f) {
            int is_duck = ((btn & CS2_BTN_DUCK) || p->ducking || (p->flags & CS2_FL_DUCKING)) ? 1 : 0;
            int is_walk = (!is_duck && (btn & CS2_BTN_WALK)) ? 1 : 0;
            vel.z = 0.0f;
            cs2_accelerate_ex(&vel, wishdir, wishspeed, CS2_ACCELERATE * sub_scale, wpn_maxspeed, sf,
                              excess_drop, is_duck, is_walk);
            vel.z = 0.0f;
            float spd = sqrtf(vel.x * vel.x + vel.y * vel.y);
            if (spd > maxspeed && maxspeed > 1.0f) { float s = maxspeed / spd; vel.x *= s; vel.y *= s; }
            CS2V3 step_vel = v3(0.5f * (vel_before.x + vel.x), 0.5f * (vel_before.y + vel.y), 0.0f);
            CS2V3 dest = v3(pos.x + step_vel.x * CS2_DT, pos.y + step_vel.y * CS2_DT, pos.z);
            CS2Trace tr;
            cs2_trace_player_ex(map, env, self_idx, pos, dest, H, &tr);
            if (tr.fraction == 1.0f) { pos = v3_ld(tr.endpos); cs2_stay_on_ground_ex(map, env, self_idx, &pos, H); }
            else { CS2V3 sv = step_vel; cs2_step_move_ex(map, env, self_idx, &pos, &sv, H); cs2_stay_on_ground_ex(map, env, self_idx, &pos, H); }
        } else {
            cs2_walk_move_ex(map, env, self_idx, p, &pos, &vel, wishdir, wishspeed, maxspeed,
                             wpn_maxspeed, sf, excess_drop, vel_before, btn, H);
        }
    } else {
        cs2_air_accelerate(&vel, wishdir, wishspeed, CS2_AIR_ACCELERATE * sub_scale);
        cs2_try_player_move_ex(map, env, self_idx, &pos, &vel, H, 0);
    }

    int was_on_ground = (p->flags & CS2_FL_ONGROUND) ? 1 : 0;
    on_ground = cs2_categorize_snap_ex(map, env, self_idx, &pos, vel, H);
    if (!on_ground) vel.z -= CS2_GRAVITY * 0.5f * CS2_DT; /* FinishGravity */
    else vel.z = 0.0f;

    int dmg = 0;
    if (on_ground && !was_on_ground && fall_vel > 0.0f) {
        if (fall_vel > CS2_FALL_SAFE_SPEED) {
            dmg = (int)((fall_vel - CS2_FALL_SAFE_SPEED) * (100.0f / (CS2_FATAL_FALL_SPEED - CS2_FALL_SAFE_SPEED)));
        }
        /* Valve CS2 ModernJump landing record (0x1582e30) */
        p->last_land_tick = p->sim_tick;
        p->last_land_vz = -fall_vel;
    }
    p->sim_tick++;
    /* Valve FinishMove (0x15addd0 / 0x15a9e10): decay stamina and recover vel_modifier at END of tick */
    if (p->stamina > 0.0f) {
        p->stamina -= CS2_STAMINA_RECOVERY * CS2_DT;
        if (p->stamina < 0.0f) p->stamina = 0.0f;
    }
    if (p->vel_modifier < 1.0f) {
        p->vel_modifier = fminf(1.0f, p->vel_modifier + CS2_TAG_RECOVERY * CS2_DT);
    }
    if (p->flinch_stack > 0.0f && p->flinch_stack < 1.0f) {
        p->flinch_stack = fminf(1.0f, p->flinch_stack + CS2_TAG_RECOVERY * CS2_DT);
    }
    if (on_ground) p->flags |= CS2_FL_ONGROUND; else p->flags &= ~CS2_FL_ONGROUND;
    v3_st(p->pos, pos);
    v3_st(p->vel, vel);
    if (dmg > 0) {
        int hp = (int)p->hp - dmg;
        if (hp <= 0) { hp = 0; p->alive = 0; p->deaths++; p->death_timer = CS2_DEATH_TIME; }
        p->hp = (int16_t)hp;
    }
    return dmg;
}

CS2_FN int cs2_player_move(CS2PlayerState* p, const CS2Action* act, const CS2Map* map) {
    return cs2_player_move_ex(p, act, map, 0, -1);
}

/* Oracle-gate entry: one tick of look + movement only (no weapons, no other players).
 * delta_yaw/delta_pitch are applied in full this tick. */
CS2_FN void cs2_step_movement_only(CS2PlayerState* p, const CS2Action* act, const CS2Map* map) {
    cs2_apply_look(p, act->delta_yaw, act->delta_pitch);
    cs2_player_move(p, act, map);
}

