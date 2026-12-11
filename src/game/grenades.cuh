#pragma once
/* Grenade throws, smoke line-of-sight, .nav helpers, and HE/flash/smoke/molotov effects. */
/* =========================================================================
 * Grenade throw: Valve CBaseCSGrenade::ThrowGrenade (full-strength primary throw)
 *   angThrow = final aim angle (eye + aim punch); pitch -= 10 * (90 - |pitch|) / 90
 *   flVel = clamp(750 * 0.9, 15, 750) = 675
 *   src = eye; hull (+-2) trace src -> src + fwd * 22; src = end - fwd * 6   (16 u out when clear)
 *   vel = fwd * flVel + player_velocity * 1.25
 * CS2Grenade.fuse holds elapsed seconds since the throw (multiples of 1/64, exact);
 * pad[0] = molotov still-think counter, pad[1] bit0 = resting on ground.
 * ========================================================================= */
/* throw_strength: 1.0 = full primary throw (675 u/s), 0.5 = medium L+R throw, 0.0 = right-click underhand. */
CS2_FN int cs2_throw_grenade_ex(CS2EnvState* env, int i, int type, float throw_strength, const CS2Map* map) {
    CS2PlayerState* p = &env->players[i];
    int slot = -1;
    for (int k = 0; k < CS2_MAX_GRENADES; ++k) if (!env->grenades[k].active) { slot = k; break; }
    if (slot < 0) return 0;
    float pitch = p->pitch + p->aim_punch_pitch * CS2_RECOIL_SCALE;
    float yaw = p->yaw + p->aim_punch_yaw * CS2_RECOIL_SCALE;
    if (pitch > 90.0f) pitch -= 360.0f;
    else if (pitch < -90.0f) pitch += 360.0f;
    pitch -= 10.0f * (90.0f - fabsf(pitch)) / 90.0f;
    float str_scale = 0.3f + 0.7f * cs2_clampf(throw_strength, 0.0f, 1.0f);
    float vel = cs2_clampf(CS2_GREN_THROW_VEL * 0.9f * str_scale, 15.0f, 750.0f);
    CS2V3 f;
    cs2_angle_vectors(yaw, pitch, &f, 0, 0);
    CS2V3 src = cs2_eye_pos_of(p);
    float s3[3] = { src.x, src.y, src.z };
    float e3[3] = { src.x + f.x * 22.0f, src.y + f.y * 22.0f, src.z + f.z * 22.0f };
    float mn[3] = { -CS2_GREN_HALF, -CS2_GREN_HALF, -CS2_GREN_HALF }, mx[3] = { CS2_GREN_HALF, CS2_GREN_HALF, CS2_GREN_HALF };
    CS2Trace tr;
    cs2_phys_trace_bbox(map, s3, e3, mn, mx, &tr);
    CS2Grenade* g = &env->grenades[slot];
    memset(g, 0, sizeof(CS2Grenade));
    g->pos[0] = tr.endpos[0] - f.x * 6.0f;
    g->pos[1] = tr.endpos[1] - f.y * 6.0f;
    g->pos[2] = tr.endpos[2] - f.z * 6.0f;
    g->vel[0] = f.x * vel + p->vel[0] * 1.25f;
    g->vel[1] = f.y * vel + p->vel[1] * 1.25f;
    g->vel[2] = f.z * vel + p->vel[2] * 1.25f;
    g->fuse = 0.0f;
    g->type = (uint8_t)type;
    g->owner = (uint8_t)i;
    g->team = p->team;
    g->active = 1;
    return 1;
}

CS2_FN int cs2_throw_grenade(CS2EnvState* env, int i, int type, const CS2Map* map) {
    return cs2_throw_grenade_ex(env, i, type, 1.0f, map);
}

/* Weapon logic for one tick given buttons: switch, reload, fire gating. */
CS2_FN void cs2_player_weapon_logic(CS2EnvState* env, int i, const CS2Action* a, const CS2Map* map) {
    CS2PlayerState* p = &env->players[i];
    cs2_weapon_tick(p);
    if (!p->alive) return;
    const CS2WeaponSpec* w = cs2_weapon_spec(p->weapon_id);
    uint32_t btn = a->buttons;
    int busy = (p->flags & (CS2_FL_PLANTING | CS2_FL_DEFUSING)) ? 1 : 0;
    int fired = 0;
    if (!busy) {
        /* weapon_req 1..CS2_MAX_WEAPONS selects weapon id (req - 1) */
        if (a->weapon_req >= 1 && a->weapon_req <= CS2_MAX_WEAPONS && a->weapon_req - 1 != (int)p->weapon_id) {
            cs2_give_weapon(p, a->weapon_req - 1);
            p->fire_cooldown = CS2_DEPLOY_TIME;
            p->draw_timer = CS2_DRAW_TIME;
            w = cs2_weapon_spec(p->weapon_id);
        }
        /* Continue Glock-18 / FAMAS 3-round burst automatic sub-shots */
        if (p->burst_shots_left > 0) {
            p->burst_timer -= CS2_DT;
            if (p->burst_timer <= 0.0f) {
                if (p->clip > 0 && p->reload_timer <= 0.0f) {
                    cs2_player_fire(env, i, map);
                    p->burst_shots_left--;
                    p->burst_timer = (p->burst_shots_left > 0) ? ((p->weapon_id == CS2_WPN_GLOCK) ? 0.05f : 0.075f) : 0.0f;
                    fired = 1;
                } else {
                    p->burst_shots_left = 0;
                    p->burst_timer = 0.0f;
                }
            }
        }
        if (btn & CS2_BTN_ATTACK2) {
            if (w->flags & (CS2_WPNF_ZOOM1 | CS2_WPNF_ZOOM2)) {
                p->scoped = 1;
            } else if ((w->flags & CS2_WPNF_BURST) && !(p->flags & CS2_FLI_ATTACK_HELD)) {
                p->burst_mode = p->burst_mode ? 0u : 1u;
                p->burst_shots_left = 0;
            } else if ((w->flags & CS2_WPNF_MELEE) && p->fire_cooldown <= 0.0f) {
                /* Valve CKnife::SecondaryAttack: 55 front stab / 180 backstab (dot > 0.475) */
                CS2V3 eye = v3(p->pos[0], p->pos[1], p->pos[2] + cs2_eye_height(p)), f;
                cs2_angle_vectors(p->yaw, p->pitch, &f, 0, 0);
                float dmg_mult = 1.0f, dist = 0.0f;
                int victim = -1, hg = 0;
                cs2_bullet_trace(env, i, map, eye, f, 48.0f, 0.0f, &dmg_mult, &dist, &victim, &hg);
                if (victim >= 0) {
                    CS2PlayerState* v = &env->players[victim];
                    CS2V3 vf;
                    cs2_angle_vectors(v->yaw, 0.0f, &vf, 0, 0);
                    float back_dot = f.x * vf.x + f.y * vf.y;
                    CS2WeaponSpec ks = *w;
                    ks.damage = (back_dot > 0.475f) ? 180.0f : 55.0f;
                    int al;
                    int dmg = cs2_compute_damage(&ks, dist, CS2_HG_CHEST, v->armor, v->has_helmet, &al);
                    cs2_apply_damage(env, i, victim, dmg < 1 ? 1 : dmg, al);
                }
                p->fire_cooldown = 1.0f;
                fired = 1;
            }
        }
        int can_reload = w->max_clip > 0 && p->clip < w->max_clip && p->reserve > 0 && p->reload_timer <= 0.0f;
        if ((btn & CS2_BTN_RELOAD) && can_reload) { p->reload_timer = w->reload_time; p->scoped = 0; }
        int is_gren_wpn = (p->weapon_id == CS2_WPN_GRENADE || p->weapon_id >= CS2_WPN_FLASHBANG);
        if ((btn & CS2_BTN_ATTACK) && p->weapon_id != CS2_WPN_C4 && !is_gren_wpn) {
            int fresh = !(p->flags & CS2_FLI_ATTACK_HELD);
            int ammo_ok = (w->flags & CS2_WPNF_MELEE) || p->clip > 0;
            if (!ammo_ok && can_reload) { p->reload_timer = w->reload_time; }
            else if (ammo_ok && p->reload_timer <= 0.0f && p->fire_cooldown <= 0.0f && (w->full_auto || fresh)) {
                cs2_player_fire(env, i, map);
                if (p->burst_mode && (w->flags & CS2_WPNF_BURST) && p->clip > 0) {
                    p->burst_shots_left = (p->clip >= 2) ? 2u : (uint8_t)p->clip;
                    p->burst_timer = (p->weapon_id == CS2_WPN_GLOCK) ? 0.05f : 0.075f;
                    p->fire_cooldown = w->cycle_time_alt > 0.1f ? w->cycle_time_alt : 0.50f; /* Valve burst volley recovery */
                }
                fired = 1;
            }
        }
    }
    /* grenade throws (one per tick, HE > flash > smoke > molotov priority) */
    if (!busy && !fired && (btn & (CS2_BTN_THROW_HE | CS2_BTN_THROW_FLASH | CS2_BTN_THROW_SMOKE | CS2_BTN_THROW_MOLOTOV))) {
        int type = 0;
        if ((btn & CS2_BTN_THROW_HE) && p->he_count > 0) type = CS2_GREN_HE;
        else if ((btn & CS2_BTN_THROW_FLASH) && p->flash_count > 0) type = CS2_GREN_FLASH;
        else if ((btn & CS2_BTN_THROW_SMOKE) && p->smoke_count > 0) type = CS2_GREN_SMOKE;
        else if ((btn & CS2_BTN_THROW_MOLOTOV) && p->molotov_count > 0) type = CS2_GREN_MOLOTOV;
        float g_str = ((btn & CS2_BTN_ATTACK2) && (btn & CS2_BTN_ATTACK)) ? 0.5f
                    : ((btn & CS2_BTN_ATTACK2) ? 0.0f : 1.0f);
        if (type && p->fire_cooldown <= 0.0f && cs2_throw_grenade_ex(env, i, type, g_str, map)) {
            if (type == CS2_GREN_HE) p->he_count--;
            else if (type == CS2_GREN_FLASH) p->flash_count--;
            else if (type == CS2_GREN_SMOKE) p->smoke_count--;
            else p->molotov_count--;
            p->fire_cooldown = CS2_DEPLOY_TIME;   /* re-deploy the gun after the throw */
            p->scoped = 0;
            fired = 1;
        }
    }
    /* Valve UpdateAccuracyPenalty: decay m_flRecoilIndex once curtime > last shot + 1.1 * cycle time.
     * fire_cooldown (before the clamp below) = cycle - time since the last shot. */
    if (!fired && p->fire_cooldown < -(CS2_RECOIL_DECAY_THRESH - 1.0f) * w->cycle_time) {
        float r = cs2_recoil_index(p);
        if (r > 0.0f) {
            float k = cs2_expf(CS2_DT * -(2.302585093f * CS2_RECOIL_DECAY_COEF));
            cs2_set_recoil_index(p, cs2_lerpf(k, 0.0f, r));
        }
    }
    if (!fired && p->fire_cooldown < 0.0f) p->fire_cooldown = 0.0f;
    if (btn & CS2_BTN_ATTACK) p->flags |= CS2_FLI_ATTACK_HELD; else p->flags &= ~CS2_FLI_ATTACK_HELD;
}

/* =========================================================================
 * Map / site helpers
 * ========================================================================= */
CS2_FN int cs2_in_site(const CS2Map* map, int site, const float* pos) {
    const float* mn = site == 0 ? map->hdr.site_a_min : map->hdr.site_b_min;
    const float* mx = site == 0 ? map->hdr.site_a_max : map->hdr.site_b_max;
    return pos[0] >= mn[0] && pos[0] <= mx[0] && pos[1] >= mn[1] && pos[1] <= mx[1] &&
           pos[2] >= mn[2] - 64.0f && pos[2] <= mx[2] + 64.0f;
}
CS2_FN CS2V3 cs2_site_center(const CS2Map* map, int site) {
    const float* mn = site == 0 ? map->hdr.site_a_min : map->hdr.site_b_min;
    const float* mx = site == 0 ? map->hdr.site_a_max : map->hdr.site_b_max;
    return v3((mn[0] + mx[0]) * 0.5f, (mn[1] + mx[1]) * 0.5f, mn[2]);
}
/* Line of sight eye -> point (no world hit before the point). */
CS2_FN int cs2_los(const CS2Map* map, CS2V3 a, CS2V3 b) {
    CS2V3 d = v3_sub(b, a);
    float dist = v3_len(d);
    if (dist < 1.0e-3f) return 1;
    d = v3_scale(d, 1.0f / dist);
    float o3[3] = { a.x, a.y, a.z }, d3[3] = { d.x, d.y, d.z };
    float t, n[3]; uint32_t s;
    return cs2_bullet_raycast(map, o3, d3, dist, &t, n, &s) < 0;
}
CS2_FN int cs2_nearest_enemy(const CS2EnvState* env, int i, float* dist_out) {
    const CS2PlayerState* p = &env->players[i];
    int best = -1;
    float bd = 1.0e30f;
    for (int j = 0; j < env->num_players; ++j) {
        const CS2PlayerState* q = &env->players[j];
        if (j == i || !q->alive || q->team == p->team) continue;
        float dx = q->pos[0] - p->pos[0], dy = q->pos[1] - p->pos[1], dz = q->pos[2] - p->pos[2];
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bd) { bd = d2; best = j; }
    }
    if (dist_out) *dist_out = best >= 0 ? sqrtf(bd) : 0.0f;
    return best;
}
CS2_FN CS2V3 cs2_eye_pos(const CS2PlayerState* p) {
    return v3(p->pos[0], p->pos[1], p->pos[2] + cs2_eye_height(p));
}

/* =========================================================================
 * Smoke line-of-sight (CS:GO LineGoesThroughSmoke): total segment length inside active smoke
 * spheres (SmokeGrenadeRadius 144) > 0.7 * radius blocks sight.
 * ========================================================================= */
CS2_FN void cs2_add_smoke_hole(CS2EnvState* env, CS2V3 p0, CS2V3 p1, float radius, float ttl) {
    int slot = 0;
    float min_ttl = 1.0e30f;
    for (int k = 0; k < CS2_MAX_SMOKE_HOLES; ++k) {
        if (!env->smoke_holes[k].active) { slot = k; break; }
        if (env->smoke_holes[k].ttl < min_ttl) { min_ttl = env->smoke_holes[k].ttl; slot = k; }
    }
    CS2SmokeHole* h = &env->smoke_holes[slot];
    v3_st(h->p0, p0); v3_st(h->p1, p1);
    h->radius = radius; h->ttl = ttl; h->active = 1;
}

/* Closest squared distance from point q to segment [p0, p1]. */
CS2_FN float cs2_pt_seg_dist2(CS2V3 q, CS2V3 p0, CS2V3 p1) {
    CS2V3 ab = v3_sub(p1, p0);
    float ab2 = v3_dot(ab, ab);
    float t = ab2 > 1.0e-8f ? cs2_clampf(v3_dot(v3_sub(q, p0), ab) / ab2, 0.0f, 1.0f) : 0.0f;
    CS2V3 c = v3_add(p0, v3_scale(ab, t));
    CS2V3 d = v3_sub(q, c);
    return v3_dot(d, d);
}

/* Smoke LOS with CS2 volumetric HE + bullet smoke carving. */
CS2_FN int cs2_los_blocked_by_smoke(const CS2EnvState* env, CS2V3 a, CS2V3 b) {
    CS2V3 d = v3_sub(b, a);
    float len = v3_len(d);
    if (len < 1.0e-3f) return 0;
    CS2V3 u = v3_scale(d, 1.0f / len);
    const float r2 = CS2_SMOKE_RADIUS * CS2_SMOKE_RADIUS;
    float total = 0.0f;
    for (int k = 0; k < CS2_MAX_SMOKES; ++k) {
        const CS2SmokeCloud* s = &env->smokes[k];
        if (!s->active) continue;
        CS2V3 oc = v3_sub(v3_ld(s->pos), a);
        float tc = v3_dot(oc, u);
        float d2 = v3_dot(oc, oc) - tc * tc;
        if (d2 >= r2) continue;
        float h = sqrtf(r2 - d2);
        float t0 = fmaxf(tc - h, 0.0f), t1 = fminf(tc + h, len);
        if (t1 <= t0) continue;
        /* Sample carved cavities along [t0, t1] if any smoke holes are active */
        int any_hole = 0;
        for (int j = 0; j < CS2_MAX_SMOKE_HOLES; ++j) if (env->smoke_holes[j].active) { any_hole = 1; break; }
        if (!any_hole) {
            total += t1 - t0;
        } else {
            const int N = 16;
            float dt = (t1 - t0) * (1.0f / (float)N);
            for (int m = 0; m < N; ++m) {
                CS2V3 pt = v3_add(a, v3_scale(u, t0 + ((float)m + 0.5f) * dt));
                int carved = 0;
                for (int j = 0; j < CS2_MAX_SMOKE_HOLES; ++j) {
                    const CS2SmokeHole* sh = &env->smoke_holes[j];
                    if (!sh->active) continue;
                    if (cs2_pt_seg_dist2(pt, v3_ld(sh->p0), v3_ld(sh->p1)) <= sh->radius * sh->radius) { carved = 1; break; }
                }
                if (!carved) total += dt;
            }
        }
    }
    return total > CS2_SMOKE_MAX_SMOKED;
}
/* World geometry + smoke line of sight (bots and privileged obs). */
CS2_FN int cs2_has_los(const CS2EnvState* env, const CS2Map* map, CS2V3 a, CS2V3 b) {
    return !cs2_los_blocked_by_smoke(env, a, b) && cs2_los(map, a, b);
}

/* =========================================================================
 * Real Valve .nav navigation (baked: areas, 128x128 area grid, all-pairs next-hop table)
 * ========================================================================= */
CS2_FN int cs2_nav_valid(const CS2Map* map) {
    return map->nav_areas && map->nav_next_hop && map->nav_grid && map->hdr.num_nav_areas > 0 &&
           map->hdr.nav_grid_res > 0 && map->hdr.nav_grid_max[0] > map->hdr.nav_grid_min[0] &&
           map->hdr.nav_grid_max[1] > map->hdr.nav_grid_min[1];
}
CS2_FN CS2V3 cs2_nav_center(const CS2Map* map, int a) {
    const CS2NavArea* n = &map->nav_areas[a];
    return v3(n->center[0], n->center[1], n->center[2]);
}
/* xy distance^2 to the area rectangle + 0.25 * dz^2 to the area center height. */
CS2_FN float cs2_nav_score(const CS2NavArea* a, float x, float y, float z) {
    float dx = x < a->bmin[0] ? a->bmin[0] - x : (x > a->bmax[0] ? x - a->bmax[0] : 0.0f);
    float dy = y < a->bmin[1] ? a->bmin[1] - y : (y > a->bmax[1] ? y - a->bmax[1] : 0.0f);
    float dz = z - a->center[2];
    return dx * dx + dy * dy + 0.25f * dz * dz;
}
/* O(1): one nav_grid read + containment check. Fallback: best-scoring area in the 5x5 cell
 * neighbourhood; full scan only if nothing plausible is near (multi-level cell collisions). */
CS2_FN int cs2_nav_find_area(const CS2Map* map, float x, float y, float z) {
    if (!cs2_nav_valid(map)) return -1;
    const CS2MapHeader* h = &map->hdr;
    int res = (int)h->nav_grid_res, N = (int)h->num_nav_areas;
    int gx = (int)floorf((x - h->nav_grid_min[0]) / (h->nav_grid_max[0] - h->nav_grid_min[0]) * (float)res);
    int gy = (int)floorf((y - h->nav_grid_min[1]) / (h->nav_grid_max[1] - h->nav_grid_min[1]) * (float)res);
    gx = gx < 0 ? 0 : (gx >= res ? res - 1 : gx);
    gy = gy < 0 ? 0 : (gy >= res ? res - 1 : gy);
    int c = (int)map->nav_grid[gy * res + gx];
    if (c >= 0 && c < N) {
        const CS2NavArea* a = &map->nav_areas[c];
        float zmax = a->center[2] + (a->center[2] - a->min_z);
        if (x >= a->bmin[0] - 1.0f && x <= a->bmax[0] + 1.0f && y >= a->bmin[1] - 1.0f && y <= a->bmax[1] + 1.0f &&
            z >= a->min_z - 24.0f && z <= zmax + 40.0f) return c;
    }
    int best = -1;
    float bs = 1.0e30f;
    for (int oy = -2; oy <= 2; ++oy) {
        int cy = gy + oy;
        if (cy < 0 || cy >= res) continue;
        for (int ox = -2; ox <= 2; ++ox) {
            int cx = gx + ox;
            if (cx < 0 || cx >= res) continue;
            int k = (int)map->nav_grid[cy * res + cx];
            if (k < 0 || k >= N) continue;
            float s = cs2_nav_score(&map->nav_areas[k], x, y, z);
            if (s < bs) { bs = s; best = k; }
        }
    }
    if (best >= 0 && bs < 64.0f * 64.0f) return best;
    for (int k = 0; k < N; ++k) {
        float s = cs2_nav_score(&map->nav_areas[k], x, y, z);
        if (s < bs) { bs = s; best = k; }
    }
    return best;
}
/* Next waypoint toward goal_area: hop = nav_next_hop[cur * N + goal] (one read); looks one hop further
 * when the straight corridor (knee height, centre and +-16 u shoulders) is clear, for corner cutting.
 * Returns the hop area (== goal when already inside it), or -1 if off-mesh / unreachable. */
CS2_FN int cs2_nav_next_waypoint(const CS2Map* map, float x, float y, float z, uint16_t goal_area, float out_wp[3]) {
    int cur = cs2_nav_find_area(map, x, y, z);
    int N = (int)map->hdr.num_nav_areas;
    if (cur < 0 || (int)goal_area >= N) return -1;
    int goal = (int)goal_area;
    if (cur == goal) { v3_st(out_wp, cs2_nav_center(map, goal)); return goal; }
    int hop = (int)map->nav_next_hop[(size_t)cur * (size_t)N + (size_t)goal];
    if (hop >= N || hop == cur) return -1;
    CS2V3 wp = cs2_nav_center(map, hop);
    if (hop != goal) {
        int hop2 = (int)map->nav_next_hop[(size_t)hop * (size_t)N + (size_t)goal];
        if (hop2 < N && hop2 != hop) {
            CS2V3 c2 = cs2_nav_center(map, hop2);
            CS2V3 p0 = v3(x, y, z + 24.0f), p1 = v3(c2.x, c2.y, c2.z + 24.0f);
            CS2V3 dd = v3_sub(p1, p0);
            float l = sqrtf(dd.x * dd.x + dd.y * dd.y);
            if (l > 1.0f) {
                CS2V3 o = v3(-dd.y / l * 16.0f, dd.x / l * 16.0f, 0.0f);
                if (cs2_los(map, p0, p1) && cs2_los(map, v3_add(p0, o), v3_add(p1, o)) && cs2_los(map, v3_sub(p0, o), v3_sub(p1, o)))
                    wp = c2;
            }
        }
    }
    v3_st(out_wp, wp);
    return hop;
}
/* Shortest-path length along the baked next-hop chain (area centres) from p to goal_pos in goal area.
 * Falls back to straight-line distance off-mesh / unreachable. */
CS2_FN float cs2_nav_path_dist(const CS2Map* map, CS2V3 p, int goal, CS2V3 goal_pos) {
    int N = (int)map->hdr.num_nav_areas;
    int cur = cs2_nav_find_area(map, p.x, p.y, p.z);
    if (cur < 0 || goal < 0 || goal >= N) return v3_len(v3_sub(goal_pos, p));
    float d = 0.0f;
    CS2V3 at = p;
    for (int it = 0; it < 512 && cur != goal; ++it) {
        int hop = (int)map->nav_next_hop[(size_t)cur * (size_t)N + (size_t)goal];
        if (hop >= N || hop == cur) break;
        CS2V3 c = cs2_nav_center(map, hop);
        d += v3_len(v3_sub(c, at));
        at = c;
        cur = hop;
    }
    return d + v3_len(v3_sub(goal_pos, at));
}

/* =========================================================================
 * Grenade effects
 * ========================================================================= */
#define CS2_PHYS_TRI_SKY  (1u << 2)   /* == CS2_PHYS_FLAG_SKY (cs2_map_io.h) */
#define CS2_STOP_EPSILON  0.1f

CS2_FN int cs2_tri_is_sky(const CS2Map* map, int tri) {
    if (tri < 0) return 0;
    uint32_t fl;
    memcpy(&fl, &map->phys_tris[tri].pad1, sizeof fl);
    return (fl & CS2_PHYS_TRI_SKY) ? 1 : 0;
}
/* Entity-in-sphere query vs the player hull AABB (CEntitySphereQuery semantics). */
CS2_FN int cs2_player_in_sphere(const CS2PlayerState* q, CS2V3 c, float r) {
    float H = cs2_player_height(q);
    float dx = c.x < q->pos[0] - CS2_PLAYER_HALF_W ? q->pos[0] - CS2_PLAYER_HALF_W - c.x : (c.x > q->pos[0] + CS2_PLAYER_HALF_W ? c.x - q->pos[0] - CS2_PLAYER_HALF_W : 0.0f);
    float dy = c.y < q->pos[1] - CS2_PLAYER_HALF_W ? q->pos[1] - CS2_PLAYER_HALF_W - c.y : (c.y > q->pos[1] + CS2_PLAYER_HALF_W ? c.y - q->pos[1] - CS2_PLAYER_HALF_W : 0.0f);
    float dz = c.z < q->pos[2] ? q->pos[2] - c.z : (c.z > q->pos[2] + H ? c.z - q->pos[2] - H : 0.0f);
    return dx * dx + dy * dy + dz * dz <= r * r;
}

/* Grenade / fire damage to victim vi credited to owner (CCSPlayer::OnTakeDamage armor math).
 * mp_friendlyfire 0 (as for bullets): teammates are skipped, the thrower takes self damage. */
CS2_FN void cs2_grenade_damage(CS2EnvState* env, int owner, int vi, float dmg, int armor_applies, float armor_ratio) {
    CS2PlayerState* v = &env->players[vi];
    CS2PlayerState* a = &env->players[owner];
    if (!v->alive || !(dmg > 0.0f)) return;
    if (vi != owner && v->team == a->team) return;
    float health = dmg;
    int armor_lost = 0;
    if (armor_applies && v->armor > 0) {
        float ratio = 0.5f * armor_ratio, bonus = 0.5f;
        float h = dmg * ratio;
        float ta = (dmg - h) * bonus;
        if (ta > (float)v->armor) { h = dmg - (float)v->armor / bonus; ta = (float)v->armor; }
        else if (ta < 0.0f) ta = 1.0f;
        health = h;
        armor_lost = (int)ta;
    }
    int idmg = (int)health;
    int taken = idmg < v->hp ? idmg : v->hp;
    if (taken < 0) taken = 0;
    v->hp = (int16_t)(v->hp - taken);
    int ar = (int)v->armor - armor_lost;
    v->armor = (int16_t)(ar < 0 ? 0 : ar);
    if (vi != owner && taken > 0) { a->damage_dealt += (float)taken; a->hit_marker_ttl = CS2_HITMARK_TTL; }
    if (v->hp <= 0) {
        v->hp = 0;
        v->alive = 0;
        v->deaths++;
        v->death_timer = CS2_DEATH_TIME;
        v->flags &= ~(CS2_FL_PLANTING | CS2_FL_DEFUSING);
        if (vi != owner) { a->kills++; a->money += CS2_GREN_KILL_AWARD; }
    }
}

/* HE: CBaseGrenade::Detonate/Explode + CCSGameRules::RadiusDamage + GetAmountOfEntityVisible. */
CS2_FN void cs2_he_detonate(CS2EnvState* env, const CS2Grenade* g, const CS2Map* map) {
    CS2V3 src = v3_ld(g->pos);
    float o3[3] = { g->pos[0], g->pos[1], g->pos[2] + 8.0f }, dn[3] = { 0.0f, 0.0f, -1.0f };
    float t, n[3]; uint32_t sf;
    if (cs2_phys_raycast(map, o3, dn, 32.0f, &t, n, &sf) >= 0)   /* pull out of the floor/wall a bit */
        src = v3(o3[0] + n[0] * 0.6f, o3[1] + n[1] * 0.6f, (o3[2] - t) + n[2] * 0.6f);
    const float sigma = CS2_HE_RADIUS / 3.0f;
    /* Valve CS2 HE smoke disruption: clears a 108 in sphere for 0.75 s through nearby smoke clouds */
    for (int s = 0; s < CS2_MAX_SMOKES; ++s) {
        if (!env->smokes[s].active) continue;
        CS2V3 ds = v3_sub(v3_ld(env->smokes[s].pos), src);
        if (v3_dot(ds, ds) <= (CS2_SMOKE_RADIUS + 108.0f) * (CS2_SMOKE_RADIUS + 108.0f)) {
            cs2_add_smoke_hole(env, src, src, 108.0f, 0.75f);
            break;
        }
    }
    for (int j = 0; j < env->num_players; ++j) {
        CS2PlayerState* q = &env->players[j];
        if (!q->alive || !cs2_player_in_sphere(q, src, CS2_HE_RADIUS)) continue;
        CS2V3 feet = v3_ld(q->pos);
        CS2V3 chest = cs2_eye_pos_of(q);                       /* BodyTarget(src, false) = EyePosition */
        float chest_h = chest.z - feet.z;
        CS2V3 head = v3(feet.x, feet.y, feet.z + CS2_PLAYER_STAND_H);   /* HumanHeight */
        float sy, cy;
        cs2_sincosf(q->yaw * CS2_DEG2RAD, &sy, &cy);
        CS2V3 rv = v3(sy * CS2_PLAYER_HALF_W, -cy * CS2_PLAYER_HALF_W, 0.0f);
        CS2V3 left = v3(feet.x - rv.x, feet.y - rv.y, feet.z + chest_h);
        CS2V3 right = v3(feet.x + rv.x, feet.y + rv.y, feet.z + chest_h);
        float pct = 0.0f;
        if (cs2_los(map, src, chest)) pct += 0.40f;
        if (cs2_los(map, src, head)) pct += 0.20f;
        if (cs2_los(map, src, feet)) pct += 0.20f;
        if (cs2_los(map, src, left)) pct += 0.10f;
        if (cs2_los(map, src, right)) pct += 0.10f;
        if (!(pct > 0.0f)) continue;
        float r = cs2_rng_range(&env->rng_state, 0.7f, 1.0f);  /* BodyTarget(src) noisy: view offset * [0.7, 1] */
        CS2V3 spot = v3(feet.x, feet.y, feet.z + cs2_eye_height(q) * r);
        CS2V3 dv = v3_sub(spot, src);
        float d2 = v3_dot(dv, dv);
        float dmg = CS2_HE_DAMAGE * cs2_expf(-d2 / (2.0f * sigma * sigma)) * pct;
        cs2_grenade_damage(env, g->owner, j, dmg, 1, CS2_HE_ARMOR_RATIO);
    }
}

/* PercentageOfFlashForPlayer: direct trace, else three 0.167 secondary probes. */
CS2_FN int cs2_flash_probe(const CS2Map* map, CS2V3 flash, CS2V3 pos, CS2V3 eye) {
    CS2V3 d = v3_sub(pos, flash);
    float len = v3_len(d);
    CS2V3 end = pos;
    if (len > 1.0e-3f) {
        CS2V3 u = v3_scale(d, 1.0f / len);
        float o3[3] = { flash.x, flash.y, flash.z }, d3[3] = { u.x, u.y, u.z };
        float t, n[3]; uint32_t sf;
        if (cs2_phys_raycast(map, o3, d3, len, &t, n, &sf) >= 0)
            end = v3_add(flash, v3_scale(u, fmaxf(t - CS2_DIST_EPS, 0.0f)));
    }
    return cs2_los(map, end, eye);
}
CS2_FN float cs2_flash_percentage(const CS2Map* map, CS2V3 eye, CS2V3 flash) {
    if (cs2_los(map, flash, eye)) return 1.0f;
    float yaw, pitch;
    cs2_vector_angles(v3_sub(eye, flash), &yaw, &pitch);
    CS2V3 r, u;
    cs2_angle_vectors(yaw, pitch, 0, &r, &u);
    r = v3_norm(r); u = v3_norm(u);
    float ret = 0.0f;
    if (cs2_flash_probe(map, flash, v3_add(flash, v3_scale(u, 50.0f)), eye)) ret += 0.167f;
    if (cs2_flash_probe(map, flash, v3_add(flash, v3_add(v3_scale(r, 75.0f), v3_scale(u, 10.0f))), eye)) ret += 0.167f;
    if (cs2_flash_probe(map, flash, v3_add(flash, v3_sub(v3_scale(u, 10.0f), v3_scale(r, 75.0f))), eye)) ret += 0.167f;
    return ret;
}
/* RadiusFlash + CCSPlayer::Blind. flash_alpha = (m_blindUntilTime - now) / CS2_FLASH_MAX_BLIND, so it
 * decays linearly to 0 exactly when Valve's IsBlind() ends; max() of overlapping flashes as in Blind(). */
CS2_FN void cs2_flash_detonate(CS2EnvState* env, const CS2Grenade* g, const CS2Map* map) {
    CS2V3 src = v3(g->pos[0], g->pos[1], g->pos[2] + 1.0f);
    const float falloff = CS2_FLASH_STRENGTH / CS2_FLASH_RADIUS;
    for (int j = 0; j < env->num_players; ++j) {
        CS2PlayerState* q = &env->players[j];
        if (!q->alive || !cs2_player_in_sphere(q, src, CS2_FLASH_RADIUS)) continue;
        CS2V3 eye = cs2_eye_pos_of(q);
        float pct = cs2_flash_percentage(map, eye, src);
        if (!(pct > 0.0f)) continue;
        float adj = CS2_FLASH_STRENGTH - v3_len(v3_sub(src, eye)) * falloff;
        if (!(adj > 0.0f)) continue;
        CS2V3 fwd;
        cs2_angle_vectors(q->yaw, q->pitch, &fwd, 0, 0);
        CS2V3 los = v3_norm(v3_sub(src, eye));
        float dot = v3_dot(los, fwd);
        float fade, hold;
        if ((double)dot >= 0.6) { fade = adj * 2.5f; hold = adj * 1.25f; }
        else if ((double)dot >= 0.3) { fade = adj * 1.75f; hold = adj * 0.8f; }
        else if ((double)dot >= -0.2) { fade = adj * 1.00f; hold = adj * 0.5f; }
        else { fade = adj * 0.5f; hold = adj * 0.25f; }
        fade *= pct;
        hold *= pct;
        float a = (hold + 0.5f * fade) * (1.0f / CS2_FLASH_MAX_BLIND);
        q->flash_alpha = fmaxf(q->flash_alpha, fminf(a, 1.0f));
    }
}

CS2_FN float cs2_remap_clamped(float v, float a, float b, float c, float d) {
    float t = (v - a) / (b - a);
    t = cs2_clampf(t, 0.0f, 1.0f);
    return c + (d - c) * t;
}
/* inferno.cpp BCheckFirePointInSmokeCloud. */
CS2_FN int cs2_fire_point_in_smoke(CS2V3 fp, CS2V3 so) {
    const float up = 2.0f * 30.0f + 4.0f, zr = 120.0f;
    float dz = fp.z - so.z;
    if (dz < -up || dz > zr) return 0;
    float r2 = 150.0f * 150.0f;
    if (dz > zr * 0.6f) {
        float t = cs2_remap_clamped(dz, zr * 0.6f, zr, 0.0f, 1.0f);
        t *= t;
        r2 = cs2_remap_clamped(t, 0.0f, 1.0f, r2, 100.0f * 100.0f);
    } else if (dz < zr * 0.15f) {
        float t = cs2_remap_clamped(dz, zr * 0.1f, -up, 0.0f, 1.0f);
        t *= t;
        r2 = cs2_remap_clamped(t, 0.0f, 1.0f, r2, 128.0f * 128.0f);
    }
    float dx = fp.x - so.x, dy = fp.y - so.y;
    return dx * dx + dy * dy <= r2;
}
/* Does smoke origin so put out fire f? Tests the flame-disc point nearest to the smoke. */
CS2_FN int cs2_smoke_covers_fire(CS2V3 so, const CS2FireZone* f) {
    float dx = so.x - f->pos[0], dy = so.y - f->pos[1];
    float d = sqrtf(dx * dx + dy * dy);
    CS2V3 fp = v3(f->pos[0], f->pos[1], f->pos[2]);
    if (d > 1.0e-3f) {
        float s = fminf(d, f->radius) / d;
        fp.x = f->pos[0] + dx * s;
        fp.y = f->pos[1] + dy * s;
    }
    return cs2_fire_point_in_smoke(fp, so);
}
CS2_FN void cs2_spawn_smoke(CS2EnvState* env, CS2V3 pos) {
    int slot = 0;
    for (int k = 0; k < CS2_MAX_SMOKES; ++k) {
        if (!env->smokes[k].active) { slot = k; break; }
        if (env->smokes[k].ttl < env->smokes[slot].ttl) slot = k;   /* full: replace the oldest */
    }
    CS2SmokeCloud* s = &env->smokes[slot];
    memset(s, 0, sizeof(CS2SmokeCloud));
    v3_st(s->pos, pos);
    s->radius = CS2_SMOKE_RADIUS;
    s->ttl = CS2_SMOKE_TTL;
    s->max_ttl = CS2_SMOKE_TTL;
    s->active = 1;
}
/* Molotov Detonate: burn at the touched floor point, else trace 10 up .. 128 down; airburst if no
 * ground (no fire); sky surfaces never ignite. */
CS2_FN void cs2_molotov_detonate(CS2EnvState* env, const CS2Grenade* g, const CS2Map* map, int touched, const float touch_pos[3]) {
    CS2V3 burn;
    if (touched) {
        burn = v3_ld(touch_pos);
    } else {
        float o3[3] = { g->pos[0], g->pos[1], g->pos[2] + 10.0f }, dn[3] = { 0.0f, 0.0f, -1.0f };
        float t, n[3]; uint32_t sf;
        int tri = cs2_phys_raycast(map, o3, dn, 138.0f, &t, n, &sf);
        if (tri < 0 || cs2_tri_is_sky(map, tri)) return;
        burn = v3(o3[0], o3[1], o3[2] - t);
    }
    int slot = 0;
    for (int k = 0; k < CS2_MAX_FIRES; ++k) {
        if (!env->fires[k].active) { slot = k; break; }
        if (env->fires[k].ttl < env->fires[slot].ttl) slot = k;
    }
    CS2FireZone* f = &env->fires[slot];
    memset(f, 0, sizeof(CS2FireZone));
    v3_st(f->pos, burn);
    f->radius = CS2_FIRE_RADIUS;
    f->ttl = CS2_FIRE_TTL;
    f->owner = g->owner;
    f->team = g->team;
    f->active = 1;
}

/* PhysicsClipVelocity with overbounce, STOP_EPSILON zeroing. */
CS2_FN CS2V3 cs2_phys_clip(CS2V3 in, CS2V3 n, float overbounce) {
    float backoff = v3_dot(in, n) * overbounce;
    float o[3] = { in.x - n.x * backoff, in.y - n.y * backoff, in.z - n.z * backoff };
    for (int k = 0; k < 3; ++k) if (o[k] > -CS2_STOP_EPSILON && o[k] < CS2_STOP_EPSILON) o[k] = 0.0f;
    return v3(o[0], o[1], o[2]);
}
CS2_FN void cs2_grenade_trace(const CS2Map* map, CS2V3 a, CS2V3 b, CS2Trace* tr) {
    float s[3] = { a.x, a.y, a.z }, e[3] = { b.x, b.y, b.z };
    float mn[3] = { -CS2_GREN_HALF, -CS2_GREN_HALF, -CS2_GREN_HALF }, mx[3] = { CS2_GREN_HALF, CS2_GREN_HALF, CS2_GREN_HALF };
    cs2_phys_trace_bbox(map, s, e, mn, mx, tr);
}

/* One 64 Hz tick of MOVETYPE_FLYGRAVITY (PhysicsAddGravityMove + PhysicsPushEntity) and
 * CBaseCSGrenadeProjectile::ResolveFlyCollisionCustom against the world.
 * Returns 1 when the grenade touched the world this tick (normal / endpos of the first contact). */
CS2_FN int cs2_grenade_physics(const CS2Map* map, CS2Grenade* g, float touch_n[3], float touch_pos[3]) {
    CS2V3 v = v3_ld(g->vel), pos = v3_ld(g->pos);
    float nvz = v.z - (CS2_GREN_GRAVITY_SCALE * CS2_GRAVITY) * CS2_DT;
    CS2V3 move = v3(v.x * CS2_DT, v.y * CS2_DT, ((v.z + nvz) * 0.5f) * CS2_DT);
    v.z = nvz;
    v.x = cs2_clampf(v.x, -CS2_MAX_VELOCITY, CS2_MAX_VELOCITY);
    v.y = cs2_clampf(v.y, -CS2_MAX_VELOCITY, CS2_MAX_VELOCITY);
    v.z = cs2_clampf(v.z, -CS2_MAX_VELOCITY, CS2_MAX_VELOCITY);
    CS2Trace tr;
    cs2_grenade_trace(map, pos, v3_add(pos, move), &tr);
    pos = v3_ld(tr.endpos);
    if (!tr.hit) { v3_st(g->pos, pos); v3_st(g->vel, v); return 0; }
    CS2V3 n = v3_ld(tr.normal);
    v3_st(touch_n, n);
    v3_st(touch_pos, pos);
    if (g->type == CS2_GREN_MOLOTOV && n.z >= CS2_MOLO_MIN_NZ) { v3_st(g->pos, pos); v3_st(g->vel, v); return 1; }
    CS2V3 nv = v3_scale(cs2_phys_clip(v, n, 2.0f), CS2_GREN_ELASTICITY);
    float sp2 = v3_dot(nv, nv);
    int rest = 0;
    if (n.z > 0.7f || (n.z > 0.1f && sp2 < CS2_GREN_SLEEP_SPEED2)) {
        if (sp2 > 96000.0f) {
            float along = v3_dot(v3_norm(nv), n);
            if (along > 0.5f) nv = v3_scale(nv, (1.0f - along) + 0.5f);
        }
        if (sp2 < CS2_GREN_SLEEP_SPEED2) { nv = v3(0.0f, 0.0f, 0.0f); rest = 1; }
    }
    if (!rest) {
        CS2V3 m2 = v3_scale(nv, (1.0f - tr.fraction) * CS2_DT);
        CS2Trace t2;
        cs2_grenade_trace(map, pos, v3_add(pos, m2), &t2);
        pos = v3_ld(t2.endpos);
    }
    v3_st(g->pos, pos);
    v3_st(g->vel, nv);
    if (rest) g->pad[1] |= 1u;
    if (g->bounces < 255) g->bounces++;
    return 1;
}

/* Grenades, smokes, fires: one tick (runs after all players moved, like Valve entity thinks). */
CS2_FN void cs2_step_grenades(CS2EnvState* env, const CS2Map* map) {
    for (int k = 0; k < CS2_MAX_GRENADES; ++k) {
        CS2Grenade* g = &env->grenades[k];
        if (!g->active) continue;
        g->fuse += CS2_DT;
        int n = (int)(g->fuse * (float)CS2_TICK_RATE + 0.5f);
        float tn[3] = { 0.0f, 0.0f, 0.0f }, tp[3] = { 0.0f, 0.0f, 0.0f };
        int touched = 0;
        if (!(g->pad[1] & 1u)) touched = cs2_grenade_physics(map, g, tn, tp);
        if (g->bounces > CS2_GREN_MAX_BOUNCES) {   /* failsafe: stop dead (HE/flash detonate now) */
            g->vel[0] = g->vel[1] = g->vel[2] = 0.0f;
            g->pad[1] |= 1u;
        }
        float spd = v3_len(v3_ld(g->vel));
        int det = 0;
        if (g->type == CS2_GREN_HE || g->type == CS2_GREN_FLASH) {
            det = (n % CS2_GREN_THINK_TICKS == 0 && n > CS2_GREN_FUSE_TICKS) || g->bounces > CS2_GREN_MAX_BOUNCES;
            if (det) {
                if (g->type == CS2_GREN_HE) cs2_he_detonate(env, g, map);
                else cs2_flash_detonate(env, g, map);
            }
        } else if (g->type == CS2_GREN_SMOKE) {
            /* OnBounced: a smoke landing next to a fire drops to the floor and pops at once */
            if (touched) {
                float o3[3] = { g->pos[0], g->pos[1], g->pos[2] }, dn[3] = { 0.0f, 0.0f, -1.0f };
                float t, nn[3]; uint32_t sf;
                if (cs2_phys_raycast(map, o3, dn, CS2_SMOKE_RADIUS, &t, nn, &sf) >= 0) {
                    CS2V3 drop = v3(o3[0], o3[1], o3[2] - fmaxf(t - CS2_DIST_EPS, 0.0f));
                    for (int f = 0; f < CS2_MAX_FIRES && !det; ++f) {
                        const CS2FireZone* fz = &env->fires[f];
                        if (!fz->active) continue;
                        float dx = fz->pos[0] - g->pos[0], dy = fz->pos[1] - g->pos[1], dz = fz->pos[2] - g->pos[2];
                        if (dx * dx + dy * dy + dz * dz > (512.0f + fz->radius) * (512.0f + fz->radius)) continue;
                        if (cs2_smoke_covers_fire(drop, fz)) {
                            v3_st(g->pos, drop);
                            g->vel[0] = g->vel[1] = g->vel[2] = 0.0f;
                            det = 1;
                        }
                    }
                }
            }
            if (!det && n >= CS2_GREN_FUSE_TICKS && (n - CS2_GREN_FUSE_TICKS) % CS2_GREN_THINK_TICKS == 0 && spd <= 0.1f) det = 1;
            if (det) cs2_spawn_smoke(env, v3_ld(g->pos));
        } else if (g->type == CS2_GREN_MOLOTOV) {
            int floor_hit = touched && tn[2] >= CS2_MOLO_MIN_NZ;
            if (n % CS2_MOLO_THINK_TICKS == 0) {   /* DetonateThink: still for > 0.5 s */
                if (spd > 5.0f) g->pad[0] = 0;
                else if (g->pad[0] < 255) g->pad[0]++;
            }
            det = floor_hit || n >= CS2_MOLO_AIR_TICKS || g->pad[0] >= 6;
            if (det) cs2_molotov_detonate(env, g, map, floor_hit, tp);
        }
        if (det) g->active = 0;
    }
    /* smoke clouds expire; fires burn, take damage ticks, and are put out by overlapping smoke */
    for (int k = 0; k < CS2_MAX_SMOKES; ++k) {
        CS2SmokeCloud* s = &env->smokes[k];
        if (!s->active) continue;
        s->ttl -= CS2_DT;
        if (s->ttl <= 0.0f) { s->ttl = 0.0f; s->active = 0; }
    }
    for (int k = 0; k < CS2_MAX_SMOKE_HOLES; ++k) {
        CS2SmokeHole* h = &env->smoke_holes[k];
        if (!h->active) continue;
        h->ttl -= CS2_DT;
        if (h->ttl <= 0.0f) { h->ttl = 0.0f; h->active = 0; }
    }
    for (int k = 0; k < CS2_MAX_FIRES; ++k) {
        CS2FireZone* f = &env->fires[k];
        if (!f->active) continue;
        for (int s = 0; s < CS2_MAX_SMOKES; ++s)
            if (env->smokes[s].active && cs2_smoke_covers_fire(v3_ld(env->smokes[s].pos), f)) { f->active = 0; break; }
        if (!f->active) continue;
        f->ttl -= CS2_DT;
        if (f->ttl <= 0.0f) { f->ttl = 0.0f; f->active = 0; continue; }
        int n = (int)((CS2_FIRE_TTL - f->ttl) * (float)CS2_TICK_RATE + 0.5f);   /* ticks burning */
        if ((n * CS2_FIRE_DMG_PERIOD_DEN) / CS2_TICK_RATE == ((n - 1) * CS2_FIRE_DMG_PERIOD_DEN) / CS2_TICK_RATE) continue;
        float el = (float)n * CS2_DT;
        float dmg = CS2_FIRE_DPS * (1.0f / (float)CS2_FIRE_DMG_PERIOD_DEN) * (el < CS2_FIRE_RAMP_TIME ? el / CS2_FIRE_RAMP_TIME : 1.0f);
        for (int j = 0; j < env->num_players; ++j) {
            const CS2PlayerState* q = &env->players[j];
            if (!q->alive) continue;
            float dx = q->pos[0] - f->pos[0], dy = q->pos[1] - f->pos[1], dz = q->pos[2] - f->pos[2];
            if (dx * dx + dy * dy <= f->radius * f->radius && fabsf(dz) < CS2_FIRE_HEIGHT)
                cs2_grenade_damage(env, f->owner, j, dmg, 0, 1.0f);   /* DMG_BURN: armor does not apply */
        }
    }
}

