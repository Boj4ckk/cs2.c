#pragma once
/* Match reset and 64 Hz simulation tick loop. */
/* =========================================================================
 * Reset
 * ========================================================================= */
/* Drop onto the physics floor via raycast: z = z_floor + 0.1. Returns 1 if valid. */
CS2_FN int cs2_snap_to_floor(const CS2Map* map, float* pos, float max_drop) {
    float o3[3] = { pos[0], pos[1], pos[2] + CS2_STEP_SIZE };
    float d3[3] = { 0.0f, 0.0f, -1.0f };
    float t, n[3]; uint32_t s;
    if (cs2_phys_raycast(map, o3, d3, max_drop + CS2_STEP_SIZE, &t, n, &s) < 0) return 0;
    if (n[2] < CS2_SLOPE_MIN_NZ) return 0;
    pos[2] = (o3[2] - t) + 0.1f;
    CS2V3 pv = v3_ld(pos);
    for (int k = 0; k < 9 && cs2_player_overlaps(map, pv, CS2_PLAYER_STAND_H); ++k) pv.z += 2.0f;
    if (cs2_player_overlaps(map, pv, CS2_PLAYER_STAND_H)) return 0;
    pos[2] = pv.z;
    return 1;
}

CS2_FN void cs2_spawn_player(CS2PlayerState* p, int team, const float* pos, float yaw, int wid, int is_bot) {
    memset(p, 0, sizeof(CS2PlayerState));
    p->pos[0] = pos[0]; p->pos[1] = pos[1]; p->pos[2] = pos[2];
    p->yaw = cs2_wrap180(yaw);
    p->hp = 100; p->armor = 100; p->has_helmet = 1;
    p->team = (uint8_t)team; p->alive = 1; p->is_bot = (uint8_t)is_bot;
    p->money = 800;
    p->vel_modifier = 1.0f; p->flinch_stack = 1.0f; p->anim_phase = 0.0f; p->death_timer = 0.0f; p->draw_timer = 0.0f; p->duck_speed = 8.0f; p->surface_friction = 1.0f; p->last_land_tick = -10000; p->last_land_vz = 0.0f; p->sim_tick = 0;
    cs2_give_weapon(p, wid);
}

/* ---- Grounded spawn sampling (never probes from world_max.z) ----------------------------
 * Walkable anchors are the map's real Valve entities: CT spawns, T spawns, then bombsite A/B
 * box centers. Every candidate floor point is found by a short downward ray from
 * (anchor or reference).z + 48 and must pass cs2_probe_ground(). */
#define CS2_SPAWN_PROBE_UP   48.0f
#define CS2_SPAWN_MAX_DROP   160.0f
#define CS2_SPAWN_TRI_SKY    (1u << 2)   /* == CS2_PHYS_FLAG_SKY (cs2_map_io.h) */

CS2_FN int cs2_num_anchors(const CS2Map* map) {
    return (int)map->hdr.num_ct_spawns + (int)map->hdr.num_t_spawns + 2;
}
CS2_FN void cs2_anchor_pos(const CS2Map* map, int k, float out[3]) {
    const CS2MapHeader* h = &map->hdr;
    int nct = (int)h->num_ct_spawns, nt = (int)h->num_t_spawns;
    if (k < nct) { out[0] = h->ct_spawns[k].pos[0]; out[1] = h->ct_spawns[k].pos[1]; out[2] = h->ct_spawns[k].pos[2]; return; }
    k -= nct;
    if (k < nt) { out[0] = h->t_spawns[k].pos[0]; out[1] = h->t_spawns[k].pos[1]; out[2] = h->t_spawns[k].pos[2]; return; }
    const float* mn = (k - nt) == 0 ? h->site_a_min : h->site_b_min;
    const float* mx = (k - nt) == 0 ? h->site_a_max : h->site_b_max;
    out[0] = (mn[0] + mx[0]) * 0.5f; out[1] = (mn[1] + mx[1]) * 0.5f; out[2] = (mn[2] + mx[2]) * 0.5f;
}

/* Floor under (x, y) found by a ray down from z_probe (<= CS2_SPAWN_MAX_DROP). Valid only if the hit
 * triangle is walkable (normal.z >= 0.7) and not a sky-clip slab, the column z+8 .. z+74 is clear
 * (headroom), and the standing hull fits (lifted <= 18 u off any lip). out = feet origin. */
CS2_FN int cs2_probe_ground(const CS2Map* map, float x, float y, float z_probe, float out[3]) {
    float o3[3] = { x, y, z_probe }, dn[3] = { 0.0f, 0.0f, -1.0f }, up[3] = { 0.0f, 0.0f, 1.0f };
    float t, n[3]; uint32_t s;
    int tri = cs2_phys_raycast(map, o3, dn, CS2_SPAWN_MAX_DROP, &t, n, &s);
    if (tri < 0 || n[2] < CS2_SLOPE_MIN_NZ) return 0;
    uint32_t tflags;
    memcpy(&tflags, &map->phys_tris[tri].pad1, sizeof tflags);
    if (tflags & CS2_SPAWN_TRI_SKY) return 0;
    float zf = z_probe - t;
    float h3[3] = { x, y, zf + 8.0f };
    if (cs2_phys_raycast(map, h3, up, 66.0f, &t, n, &s) >= 0) return 0;
    CS2V3 pv = v3(x, y, zf + 0.1f);
    for (int k = 0; k < 9 && cs2_player_overlaps(map, pv, CS2_PLAYER_STAND_H); ++k) pv.z += 2.0f;
    if (cs2_player_overlaps(map, pv, CS2_PLAYER_STAND_H)) return 0;
    if (!cs2_categorize(map, pv, v3(0.0f, 0.0f, 0.0f), CS2_PLAYER_STAND_H)) return 0; /* sim's own ground test */
    out[0] = pv.x; out[1] = pv.y; out[2] = pv.z;
    return 1;
}

/* Horizontal chest-height ray from feet origin `from` along yaw_deg; returns free distance (<= maxd). */
CS2_FN float cs2_free_dist(const CS2Map* map, const float from[3], float yaw_deg, float maxd) {
    float s, c;
    cs2_sincosf(yaw_deg * CS2_DEG2RAD, &s, &c);
    float o3[3] = { from[0], from[1], from[2] + 40.0f }, d3[3] = { c, s, 0.0f };
    float t, n[3]; uint32_t sf;
    return cs2_phys_raycast(map, o3, d3, maxd, &t, n, &sf) >= 0 ? t : maxd;
}

/* Grounded point at horizontal distance dist (clamped to keep 24 u off the first wall) from `from`
 * along yaw_deg, floor probed from from.z + 48, |dz| <= 80. Returns 1 on success. */
CS2_FN int cs2_ground_along(const CS2Map* map, const float from[3], float yaw_deg, float dist, float min_dist, float out[3]) {
    float fd = cs2_free_dist(map, from, yaw_deg, dist + 24.0f);
    if (fd < dist + 24.0f) dist = fd - 24.0f;
    if (dist < min_dist) return 0;
    float s, c;
    cs2_sincosf(yaw_deg * CS2_DEG2RAD, &s, &c);
    float p[3];
    if (!cs2_probe_ground(map, from[0] + c * dist, from[1] + s * dist, from[2] + CS2_SPAWN_PROBE_UP, p)) return 0;
    if (fabsf(p[2] - from[2]) > 80.0f) return 0;
    out[0] = p[0]; out[1] = p[1]; out[2] = p[2];
    return 1;
}

/* Head-height (z + 52) line of sight between two feet origins. */
CS2_FN int cs2_spawn_los(const CS2Map* map, const float a[3], const float b[3]) {
    return cs2_los(map, v3(a[0], a[1], a[2] + 52.0f), v3(b[0], b[1], b[2] + 52.0f));
}

/* Grounded point near anchor k: the anchor floor itself, moved 0..max_off along an unobstructed
 * horizontal ray when possible. Returns 1 on success. */
CS2_FN int cs2_anchor_ground(const CS2Map* map, uint32_t* rng, int k, float max_off, float out[3]) {
    float a[3], g[3];
    cs2_anchor_pos(map, k, a);
    if (!cs2_probe_ground(map, a[0], a[1], a[2] + CS2_SPAWN_PROBE_UP, g)) { out[0] = a[0]; out[1] = a[1]; out[2] = a[2]; return 0; }
    float yaw = cs2_rng_range(rng, -180.0f, 180.0f), off = cs2_rng_range(rng, 0.0f, max_off);
    if (off > 8.0f && cs2_ground_along(map, g, yaw, off, 0.0f, out)) return 1;
    out[0] = g[0]; out[1] = g[1]; out[2] = g[2];
    return 1;
}

/* Duel pair: up to 16 random tries of (anchor point p0, p1 at 180..480 u along a clear ray), both on
 * walkable floor, |dz| <= 80, head-height LOS. Deterministic fallback: first grounded anchor (CT
 * spawn 0 first) + first clear point on a fixed 8-yaw x 4-distance scan. Returns 1 if LOS holds. */
CS2_FN int cs2_duel_pair(const CS2Map* map, uint32_t* rng, float p0[3], float p1[3]) {
    int na = cs2_num_anchors(map);
    for (int tr = 0; tr < 16; ++tr) {
        int k = (int)(cs2_rng_u32(rng) % (uint32_t)na);
        if (!cs2_anchor_ground(map, rng, k, 96.0f, p0)) continue;
        float yaw = cs2_rng_range(rng, -180.0f, 180.0f), dist = cs2_rng_range(rng, 180.0f, 480.0f);
        if (!cs2_ground_along(map, p0, yaw, dist, 180.0f, p1)) continue;
        if (cs2_spawn_los(map, p0, p1)) return 1;
    }
    const float dists[4] = { 320.0f, 240.0f, 400.0f, 180.0f };
    int have0 = 0;
    for (int k = 0; k < na; ++k) {
        float a[3];
        cs2_anchor_pos(map, k, a);
        if (!cs2_probe_ground(map, a[0], a[1], a[2] + CS2_SPAWN_PROBE_UP, p0)) continue;
        have0 = 1;
        for (int di = 0; di < 4; ++di)
            for (int yi = 0; yi < 8; ++yi)
                if (cs2_ground_along(map, p0, -180.0f + 45.0f * (float)yi, dists[di], 180.0f, p1) && cs2_spawn_los(map, p0, p1))
                    return 1;
    }
    /* no anchor yields a clear pair (never seen on the 4 baked maps): raw spawns, snapped */
    if (!have0) { cs2_anchor_pos(map, 0, p0); cs2_snap_to_floor(map, p0, CS2_SPAWN_MAX_DROP); }
    cs2_anchor_pos(map, na > 1 ? 1 : 0, p1);
    cs2_snap_to_floor(map, p1, CS2_SPAWN_MAX_DROP);
    return 0;
}

/* Real Valve team spawn: player k of a team takes spawn (k + offset) % ns, offset drawn once per team
 * per round, so the first ns players stand exactly on distinct info_player_* entities (no jitter). */
CS2_FN void cs2_spawn_point(const CS2Map* map, int team, int k, uint32_t offset, uint32_t* rng, float* out, float* yaw) {
    const CS2MapHeader* h = &map->hdr;
    uint32_t ns = team == 0 ? h->num_t_spawns : h->num_ct_spawns;
    const CS2Spawn* sp = team == 0 ? h->t_spawns : h->ct_spawns;
    if (ns == 0) { /* team has no spawn entities: any real anchor (other team / site), never world_max */
        *yaw = 0.0f;
        cs2_anchor_ground(map, rng, (int)(cs2_rng_u32(rng) % (uint32_t)cs2_num_anchors(map)), 64.0f, out);
        return;
    }
    uint32_t idx = ((uint32_t)k + offset) % ns;
    out[0] = sp[idx].pos[0]; out[1] = sp[idx].pos[1]; out[2] = sp[idx].pos[2];
    *yaw = sp[idx].yaw;
    if ((uint32_t)k >= ns) { out[0] += cs2_rng_range(rng, -48.0f, 48.0f); out[1] += cs2_rng_range(rng, -48.0f, 48.0f); }
    float tmp[3] = { out[0], out[1], out[2] };
    if (cs2_snap_to_floor(map, tmp, 512.0f)) { out[0] = tmp[0]; out[1] = tmp[1]; out[2] = tmp[2]; }
}

CS2_FN float cs2_yaw_to(const float* a, const float* b) {
    return cs2_atan2f(b[1] - a[1], b[0] - a[0]) * CS2_RAD2DEG;
}

/* Reset one env. mode: 0 duel_1v1, 1 skirmish_2v2, 2 comp_5v5, 3 free_roam, 4 fullmap_1v1. */
CS2_FN void cs2_env_reset(CS2EnvState* env, const CS2Map* map, uint32_t seed, uint8_t mode) {
    uint32_t ep = env->ep_count;
    memset(env, 0, sizeof(CS2EnvState));
    env->ep_count = ep;
    env->rng_state = cs2_hash_u32(seed ^ 0x9E3779B9u);
    uint32_t* rng = &env->rng_state;
    env->mode = mode > 4 ? 3 : mode;
    env->controlled_idx = 0;
    env->bomb_site = (uint8_t)(cs2_rng_u32(rng) & 1u);
    int agent_team = 0;
    float pos[CS2_MAX_PLAYERS][3];
    float yaw[CS2_MAX_PLAYERS];
    int team[CS2_MAX_PLAYERS];
    int np = 1;
    float pitch[CS2_MAX_PLAYERS];
    for (int k = 0; k < CS2_MAX_PLAYERS; ++k) pitch[k] = 0.0f;
    if (env->mode == 0 || env->mode == 1) {
        agent_team = (int)(cs2_rng_u32(rng) & 1u);
        np = env->mode == 0 ? 2 : 4;
        const int h = np / 2;               /* players [0,h) = agent side, [h,np) = enemies */
        float pa[3], pb[3];
        cs2_duel_pair(map, rng, pa, pb);
        int swap = (int)(cs2_rng_u32(rng) & 1u);  /* agent is not always the anchor-side player */
        for (int c = 0; c < 3; ++c) { pos[0][c] = swap ? pb[c] : pa[c]; pos[h][c] = swap ? pa[c] : pb[c]; }
        for (int k = 0; k < np; ++k) team[k] = k < h ? agent_team : 1 - agent_team;
        for (int k = 1; k < np; ++k) {      /* 2v2 teammates: 48..112 u off their leader along a clear ray */
            if (k == h) continue;
            const float* lead = pos[k < h ? 0 : h];
            /* separate statements: argument evaluation order differs between host and device compilers */
            float ty = cs2_rng_range(rng, -180.0f, 180.0f);
            float td = cs2_rng_range(rng, 48.0f, 112.0f);
            if (!cs2_ground_along(map, lead, ty, td, 40.0f, pos[k]))
                for (int c = 0; c < 3; ++c) pos[k][c] = lead[c];
        }
        for (int k = 0; k < np; ++k) {
            const float* tgt = pos[k < h ? h : 0];
            CS2V3 d = v3(tgt[0] - pos[k][0], tgt[1] - pos[k][1], tgt[2] - pos[k][2]);
            float yy, pp;
            cs2_vector_angles(d, &yy, &pp);
            float jy = k == 0 ? 25.0f : 30.0f, jp = k == 0 ? 6.0f : 3.0f;
            yaw[k] = yy + cs2_rng_range(rng, -jy, jy);
            pitch[k] = cs2_clampf(pp + cs2_rng_range(rng, -jp, jp), -89.0f, 89.0f);
        }
        env->max_ticks = env->mode == 0 ? 30 * CS2_TICK_RATE : 60 * CS2_TICK_RATE;
    } else if (env->mode == 2 || env->mode == 4) {
        /* comp_5v5 (agent = T player 0) / fullmap_1v1 (agent side random): real Valve team spawns */
        np = env->mode == 2 ? 10 : 2;
        const int h = np / 2;
        agent_team = env->mode == 2 ? 0 : (int)(cs2_rng_u32(rng) & 1u);
        uint32_t off_t = cs2_rng_u32(rng), off_ct = cs2_rng_u32(rng);
        for (int k = 0; k < np; ++k) {
            team[k] = k < h ? agent_team : 1 - agent_team;
            cs2_spawn_point(map, team[k], k < h ? k : k - h, team[k] == 0 ? off_t : off_ct, rng, pos[k], &yaw[k]);
        }
        env->max_ticks = 115 * CS2_TICK_RATE;
    } else {
        np = 1;
        team[0] = (int)(cs2_rng_u32(rng) & 1u);
        /* random real anchor + 0..160 u clear offset; deterministic scan over anchors if it misses */
        int na = cs2_num_anchors(map);
        int ok = cs2_anchor_ground(map, rng, (int)(cs2_rng_u32(rng) % (uint32_t)na), 160.0f, pos[0]);
        for (int k = 0; k < na && !ok; ++k) ok = cs2_anchor_ground(map, rng, k, 160.0f, pos[0]);
        yaw[0] = cs2_rng_range(rng, -180.0f, 180.0f);
        env->max_ticks = 60 * CS2_TICK_RATE;
    }
    env->num_players = np;
    for (int k = 0; k < np; ++k) {
        int wid = team[k] == 0 ? CS2_WPN_AK47 : CS2_WPN_M4A4;
        cs2_spawn_player(&env->players[k], team[k], pos[k], yaw[k], wid, k == 0 ? 0 : 1);
        CS2PlayerState* p = &env->players[k];
        p->pitch = pitch[k];
        if (env->mode != 3) { p->he_count = 1; p->flash_count = 1; p->smoke_count = 1; p->molotov_count = 1; }
        /* bit 0: T -> the round's bomb site; CT -> alternate defended sites by index */
        p->nav_goal_site = (uint8_t)(team[k] == 0 ? (env->bomb_site & 1u) : ((uint32_t)k & 1u));
        if (cs2_categorize(map, v3_ld(p->pos), v3_ld(p->vel), CS2_PLAYER_STAND_H)) p->flags |= CS2_FL_ONGROUND;
    }
    env->round_ticks_left = env->max_ticks;
}

/* =========================================================================
 * Environment tick / step
 * ========================================================================= */
CS2_FN void cs2_objective_logic(CS2EnvState* env, int i, const CS2Action* a, const CS2Map* map) {
    CS2PlayerState* p = &env->players[i];
    if (!p->alive || !cs2_mode_objective(env->mode)) { p->flags &= ~(CS2_FL_PLANTING | CS2_FL_DEFUSING); return; }
    int onground = (p->flags & CS2_FL_ONGROUND) ? 1 : 0;
    int use = (a->buttons & CS2_BTN_USE) ? 1 : 0;
    if (p->team == 0 && !env->bomb_planted) {
        int site = cs2_in_site(map, 0, p->pos) ? 0 : (cs2_in_site(map, 1, p->pos) ? 1 : -1);
        if (use && onground && site >= 0) {
            if (!(p->flags & CS2_FL_PLANTING)) { p->flags |= CS2_FL_PLANTING; p->reload_timer = 0.0f; }
            p->reload_timer += CS2_DT;
            if (p->reload_timer >= CS2_PLANT_TIME) {
                env->bomb_planted = 1;
                env->bomb_site = (uint8_t)site;
                env->bomb_timer = CS2_BOMB_TIMER;
                v3_st(env->bomb_pos, v3_ld(p->pos));
                p->flags &= ~CS2_FL_PLANTING;
                p->reload_timer = 0.0f;
            }
            return;
        }
    } else if (p->team == 1 && env->bomb_planted) {
        float dx = env->bomb_pos[0] - p->pos[0], dy = env->bomb_pos[1] - p->pos[1], dz = env->bomb_pos[2] - p->pos[2];
        if (use && onground && dx * dx + dy * dy + dz * dz < 64.0f * 64.0f) {
            if (!(p->flags & CS2_FL_DEFUSING)) { p->flags |= CS2_FL_DEFUSING; p->reload_timer = 0.0f; }
            p->reload_timer += CS2_DT;
            float def_time = p->has_defuser ? (CS2_DEFUSE_TIME * 0.5f) : CS2_DEFUSE_TIME;
            if (p->reload_timer >= def_time) {
                env->done = 1; env->winner = 2; env->round_win_reason = 3;
                p->flags &= ~CS2_FL_DEFUSING;
                p->reload_timer = 0.0f;
            }
            return;
        }
    }
    if (p->flags & (CS2_FL_PLANTING | CS2_FL_DEFUSING)) {
        p->flags &= ~(CS2_FL_PLANTING | CS2_FL_DEFUSING);
        p->reload_timer = 0.0f;
    }
}

/* Valve CS2 competitive round economy payout (loss bonus $1400..$3400, win $3250/$3500, +$800 plant). */
CS2_FN void cs2_award_round_economy(CS2EnvState* env, int winner_team, int win_reason) {
    if (winner_team != 1 && winner_team != 2) return;
    int w_idx = winner_team - 1;
    int l_idx = 1 - w_idx;
    if (env->loss_streak[w_idx] > 0) env->loss_streak[w_idx]--;
    if (env->loss_streak[l_idx] < 4) env->loss_streak[l_idx]++;
    int win_pay = (win_reason == 2 || win_reason == 3) ? 3500 : 3250;
    int loss_pay = 1400 + 500 * (int)env->loss_streak[l_idx];
    for (int j = 0; j < env->num_players; ++j) {
        CS2PlayerState* pl = &env->players[j];
        int add = ((int)pl->team == w_idx) ? win_pay : loss_pay;
        if (pl->team == 0 && winner_team == 2 && env->bomb_planted) add += 800;
        if (pl->team == 0 && winner_team == 2 && win_reason == 4 && pl->alive) add = 0;
        pl->money += add;
        if (pl->money > 16000) pl->money = 16000;
    }
}

CS2_FN void cs2_round_logic(CS2EnvState* env) {
    if (env->tracer_ttl > 0) env->tracer_ttl--;
    env->tick++;
    env->round_ticks_left--;
    if (env->done) return;
    const CS2PlayerState* ag = &env->players[env->controlled_idx];
    if (env->mode != 3) {
        int t_alive = 0, ct_alive = 0;
        for (int j = 0; j < env->num_players; ++j) {
            if (!env->players[j].alive) continue;
            if (env->players[j].team == 0) t_alive++; else ct_alive++;
        }
        if (env->bomb_planted) {
            env->bomb_timer -= CS2_DT;
            if (env->bomb_timer <= 0.0f) { env->done = 1; env->winner = 1; }
            else if (ct_alive == 0) { env->done = 1; env->winner = 1; }
        } else {
            if (t_alive == 0) { env->done = 1; env->winner = 2; }
            else if (ct_alive == 0) { env->done = 1; env->winner = 1; }
            else if (env->round_ticks_left <= 0) { env->done = 1; env->winner = cs2_mode_objective(env->mode) ? 2 : 0; }
        }
    }
    if (!ag->alive) env->done = 1;
    if (env->tick >= env->max_ticks) env->done = 1;
}

/* V4 render-only animation state: death / draw countdowns and the ground-speed-driven run phase
 * (one stride per CS2_ANIM_STRIDE inches). Nothing in movement, weapons or bots reads these. */
CS2_FN void cs2_anim_tick(CS2PlayerState* p) {
    if (p->death_timer > 0.0f) p->death_timer = fmaxf(0.0f, p->death_timer - CS2_DT);
    if (p->draw_timer > 0.0f) p->draw_timer = fmaxf(0.0f, p->draw_timer - CS2_DT);
    if (p->alive && (p->flags & CS2_FL_ONGROUND)) {
        float spd = sqrtf(p->vel[0] * p->vel[0] + p->vel[1] * p->vel[1]);
        float ph = p->anim_phase + spd * (CS2_DT / CS2_ANIM_STRIDE);
        ph = ph - floorf(ph);
        p->anim_phase = ph;
    }
}

/* One 64 Hz tick for the whole env. act = controlled player's action (deltas already per-tick). */
CS2_FN void cs2_env_tick(CS2EnvState* env, const CS2Action* act, const CS2Map* map) {
    for (int i = 0; i < env->num_players; ++i) {   /* flash blindness runs out linearly (see cs2_flash_detonate) */
        CS2PlayerState* p = &env->players[i];
        if (p->flash_alpha > 0.0f) p->flash_alpha = fmaxf(0.0f, p->flash_alpha - CS2_DT * (1.0f / CS2_FLASH_MAX_BLIND));
    }
    for (int i = 0; i < env->num_players; ++i) {
        CS2PlayerState* p = &env->players[i];
        if (!p->alive) { cs2_weapon_tick(p); cs2_anim_tick(p); continue; }
        CS2Action a;
        if (i == env->controlled_idx) a = *act;
        else if (p->is_bot) cs2_bot_decide(env, i, map, &a);
        else a = cs2_decode_discrete_action(0);
        cs2_apply_look(p, a.delta_yaw, a.delta_pitch);
        cs2_objective_logic(env, i, &a, map);
        cs2_player_move_ex(p, &a, map, env, i);
        cs2_player_weapon_logic(env, i, &a, map);
        /* Interactive door USE toggle + dropped weapon / C4 pickup */
        if (env->num_dyn_ents > 0 && (a.buttons & CS2_BTN_USE)) {
            for (int k = 0; k < (int)env->num_dyn_ents && k < CS2_MAX_DYN_ENTS; ++k) {
                CS2DynEntity* de = &env->dyn_ents[k];
                if (!de->active || de->broken || de->type != CS2_DYN_DOOR_ROT) continue;
                float dx = de->pivot[0] - p->pos[0], dy = de->pivot[1] - p->pos[1], dz = de->pivot[2] - p->pos[2];
                if (dx * dx + dy * dy + dz * dz < 96.0f * 96.0f) {
                    de->is_open = de->is_open ? 0u : 1u;
                    break;
                }
            }
        }
        for (int k = 0; k < CS2_MAX_GROUND_ITEMS; ++k) {
            CS2GroundItem* gi = &env->ground_items[k];
            if (!gi->active) continue;
            float dx = gi->pos[0] - p->pos[0], dy = gi->pos[1] - p->pos[1], dz = gi->pos[2] - p->pos[2];
            if (dx * dx + dy * dy + dz * dz > 42.0f * 42.0f) continue;
            if (gi->is_c4) {
                if (p->team == 0 && !env->bomb_planted) { gi->active = 0; cs2_give_weapon(p, CS2_WPN_C4); }
            } else if (p->weapon_id == CS2_WPN_KNIFE || (a.buttons & CS2_BTN_USE)) {
                p->weapon_id = gi->weapon_id; p->clip = gi->clip; p->reserve = gi->reserve;
                p->reload_timer = 0.0f; p->scoped = 0; gi->active = 0;
            }
        }
        cs2_anim_tick(p);
    }
    /* Smoothly rotate active hinged map doors toward open/closed target yaw (180 deg/s) */
    for (int k = 0; k < (int)env->num_dyn_ents && k < CS2_MAX_DYN_ENTS; ++k) {
        CS2DynEntity* de = &env->dyn_ents[k];
        if (!de->active || de->broken || de->type != CS2_DYN_DOOR_ROT) continue;
        float tgt = de->is_open ? de->yaw_open : de->yaw_closed;
        float diff = tgt - de->cur_yaw;
        float step = 180.0f * CS2_DT;
        if (fabsf(diff) <= step) de->cur_yaw = tgt;
        else de->cur_yaw += (diff > 0.0f ? step : -step);
    }
    cs2_step_grenades(env, map);
    cs2_round_logic(env);
}

/* Bomb-mode progress potential for the controlled player: shortest .nav path length (straight line when
 * the map has no .nav) to the active objective: planted C4, else T -> its bomb site, CT -> nearest enemy.
 * Returns the target kind (1 bomb, 2 site, 3 enemy) or 0 if none; *d = distance. */
CS2_FN int cs2_objective_progress(const CS2EnvState* env, const CS2Map* map, float* d) {
    const CS2PlayerState* ag = &env->players[env->controlled_idx];
    *d = 0.0f;
    if (!cs2_mode_objective(env->mode) || !ag->alive) return 0;
    CS2V3 tgt;
    int goal = -1, kind;
    const int nav = cs2_nav_valid(map);
    if (env->bomb_planted) {
        tgt = v3_ld(env->bomb_pos); kind = 1;
        if (nav) goal = cs2_nav_find_area(map, tgt.x, tgt.y, tgt.z);
    } else if (ag->team == 0) {
        tgt = cs2_site_center(map, env->bomb_site); kind = 2;
        if (nav) goal = env->bomb_site == 0 ? (int)map->hdr.site_a_nav : (int)map->hdr.site_b_nav;
    } else {
        float dist;
        int e = cs2_nearest_enemy(env, env->controlled_idx, &dist);
        if (e < 0) return 0;
        tgt = v3_ld(env->players[e].pos); kind = 3;
        if (nav) goal = cs2_nav_find_area(map, tgt.x, tgt.y, tgt.z);
    }
    CS2V3 pos = v3_ld(ag->pos);
    *d = (nav && goal >= 0) ? cs2_nav_path_dist(map, pos, goal, tgt) : v3_len(v3_sub(tgt, pos));
    return kind;
}
#define CS2_PROGRESS_REWARD 0.0005f   /* per inch of shortest-path progress (~1.5 per dust2 spawn->site) */
#define CS2_PLANT_REWARD    1.0f
#define CS2_DEFUSE_REWARD   1.0f

/* One agent step = ticks_per_step ticks with the action held (look deltas spread evenly).
 * Writes env->last_reward / ep_reward; returns reward. */
CS2_FN float cs2_env_step(CS2EnvState* env, const CS2Action* act, const CS2Map* map, int ticks_per_step) {
    if (env->done) { env->last_reward = 0.0f; return 0.0f; }
    if (ticks_per_step < 1) ticks_per_step = 1;
    const CS2PlayerState* ag = &env->players[env->controlled_idx];
    int k0 = ag->kills, d0 = ag->deaths, hp0 = ag->hp;
    float dmg0 = ag->damage_dealt;
    float x0 = ag->pos[0], y0 = ag->pos[1];
    float prog0;
    int kind0 = cs2_objective_progress(env, map, &prog0);
    uint8_t planted0 = env->bomb_planted;
    CS2Action a = *act;
    a.delta_yaw = act->delta_yaw / (float)ticks_per_step;
    a.delta_pitch = act->delta_pitch / (float)ticks_per_step;
    for (int t = 0; t < ticks_per_step && !env->done; ++t) cs2_env_tick(env, &a, map);
    ag = &env->players[env->controlled_idx];
    float r = 1.0f * (float)(ag->kills - k0) - 1.0f * (float)(ag->deaths - d0)
            + 0.005f * (ag->damage_dealt - dmg0) - 0.005f * (float)(hp0 - ag->hp);
    if (env->mode == 3) {
        float dx = ag->pos[0] - x0, dy = ag->pos[1] - y0;
        r += 0.0005f * sqrtf(dx * dx + dy * dy);
    }
    if (cs2_mode_objective(env->mode)) {
        float prog1;
        int kind1 = cs2_objective_progress(env, map, &prog1);
        if (kind0 && kind0 == kind1) r += CS2_PROGRESS_REWARD * (prog0 - prog1);   /* potential-based shaping */
        if (!planted0 && env->bomb_planted && ag->team == 0) r += CS2_PLANT_REWARD;
        if (env->done && env->winner == 2 && env->bomb_planted && ag->team == 1) r += CS2_DEFUSE_REWARD;
    }
    if (env->done && env->winner != 0 && env->mode != 3)
        r += (env->winner == (uint8_t)(ag->team + 1)) ? 2.0f : -2.0f;
    env->last_reward = r;
    env->ep_reward += r;
    return r;
}

/* Auto-reset seed derivation shared by CPU and GPU paths. */
CS2_FN void cs2_env_auto_reset(CS2EnvState* env, const CS2Map* map) {
    uint32_t ep = env->ep_count + 1u;
    uint32_t seed = cs2_rng_u32(&env->rng_state) ^ (ep * 0x85EBCA6Bu);
    uint8_t mode = env->mode;
    cs2_env_reset(env, map, seed, mode);
    env->ep_count = ep;
}
CS2_FN uint32_t cs2_env_seed(uint32_t seed, int i) {
    return cs2_hash_u32(seed ^ cs2_hash_u32((uint32_t)i * 0x27D4EB2Fu + 0x165667B1u));
}
