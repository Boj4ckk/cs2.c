#pragma once
/* Tactical bot AI, discrete action decoder, and observations. */
/* =========================================================================
 * Tactical bot AI
 * ========================================================================= */
CS2_FN float cs2_probe(const CS2Map* map, CS2V3 o, float yaw_deg, float maxd) {
    float s, c;
    cs2_sincosf(yaw_deg * CS2_DEG2RAD, &s, &c);
    float o3[3] = { o.x, o.y, o.z }, d3[3] = { c, s, 0.0f };
    float t, n[3]; uint32_t sf;
    return cs2_phys_raycast(map, o3, d3, maxd, &t, n, &sf) >= 0 ? t : maxd;
}

/* Visible ticks before a bot may fire. 1v1 modes (0 duel, 4 full-map): 20..36 ticks (0.31..0.56 s),
 * deterministic per episode/player, so a learning pixel policy gets a few decisions to react; others: 12. */
CS2_FN int cs2_bot_reaction_ticks(const CS2EnvState* env, int i) {
    if (env->mode != 0 && env->mode != 4) return 12;
    return 20 + (int)(cs2_hash_u32(env->ep_count * 0x9E3779B1u + (uint32_t)i * 0x85EBCA6Bu) % 17u);
}
/* Bomb-objective modes: 2 comp_5v5, 4 fullmap_1v1. */
CS2_FN int cs2_mode_objective(int mode) { return mode == 2 || mode == 4; }

/* Own flashbang >= 0.9 s into its fuse (about to pop): returns 1 and its position. */
CS2_FN int cs2_bot_own_flash(const CS2EnvState* env, int i, CS2V3* gp) {
    for (int k = 0; k < CS2_MAX_GRENADES; ++k) {
        const CS2Grenade* g = &env->grenades[k];
        if (g->active && g->type == CS2_GREN_FLASH && (int)g->owner == i && g->fuse >= 0.9f) { *gp = v3_ld(g->pos); return 1; }
    }
    return 0;
}
/* Steer view toward a world point (0.35 gain, clamped). Returns |yaw err| + |pitch err| in degrees. */
CS2_FN float cs2_bot_face(const CS2PlayerState* p, CS2V3 eye, CS2V3 tgt, float max_turn, CS2Action* out) {
    float dy, dp;
    cs2_vector_angles(v3_sub(tgt, eye), &dy, &dp);
    float ey = cs2_wrap180(dy - p->yaw), ep = dp - p->pitch;
    out->delta_yaw = -cs2_clampf(ey * 0.35f, -max_turn, max_turn);
    out->delta_pitch = cs2_clampf(ep * 0.35f, -max_turn, max_turn);
    return fabsf(ey) + fabsf(ep);
}

CS2_FN void cs2_bot_decide(CS2EnvState* env, int i, const CS2Map* map, CS2Action* out) {
    CS2PlayerState* p = &env->players[i];
    uint32_t* rng = &env->rng_state;
    memset(out, 0, sizeof(CS2Action));
    if (!p->alive) return;
    const CS2WeaponSpec* w = cs2_weapon_spec(p->weapon_id);
    const int objective = cs2_mode_objective(env->mode);
    const int duelish = env->mode == 0 || env->mode == 4;
    float dist;
    int e = cs2_nearest_enemy(env, i, &dist);
    CS2V3 eye = cs2_eye_pos(p);
    const int blind = p->flash_alpha > 0.0f;   /* CCSPlayer::IsBlind(): now < m_blindUntilTime */
    int visible = 0;
    CS2V3 aim = eye;
    if (e >= 0 && dist < 4096.0f && !blind) {
        const CS2PlayerState* q = &env->players[e];
        float s = cs2_player_height(q) * (1.0f / CS2_PLAYER_STAND_H);
        CS2V3 head = v3(q->pos[0], q->pos[1], q->pos[2] + cs2_eye_height(q) + 2.0f);
        CS2V3 chest = v3(q->pos[0], q->pos[1], q->pos[2] + 46.0f * s);
        int prefer_head = ((i + (int)env->ep_count) % 3) == 0;
        if (prefer_head && cs2_has_los(env, map, eye, head)) { visible = 1; aim = head; }
        else if (cs2_has_los(env, map, eye, chest)) { visible = 1; aim = chest; }
        else if (cs2_has_los(env, map, eye, head)) { visible = 1; aim = head; }
    }
    CS2V3 fw, rt;
    cs2_angle_vectors(p->yaw, 0.0f, &fw, &rt, 0);
    if (objective && env->bomb_planted && p->team == 1)   /* retake: every CT rotates to the planted site */
        p->nav_goal_site = (uint8_t)((p->nav_goal_site & ~1u) | (env->bomb_site & 1u));
    {
        CS2V3 gp;
        if (!blind && cs2_bot_own_flash(env, i, &gp)) {   /* own flash about to pop: turn away from it */
            CS2V3 away = v3(eye.x + (eye.x - gp.x), eye.y + (eye.y - gp.y), eye.z);
            cs2_bot_face(p, eye, away, 30.0f, out);
            out->move_fwd = -1.0f;
            return;
        }
    }
    if (visible) {
        int react = cs2_bot_react(p) + 1;
        cs2_bot_set_react(p, react);
        float dy, dp;
        cs2_vector_angles(v3_sub(aim, eye), &dy, &dp);
        float ey = cs2_wrap180(dy - (p->yaw + p->aim_punch_yaw * CS2_RECOIL_SCALE));
        float ep = dp - (p->pitch + p->aim_punch_pitch * CS2_RECOIL_SCALE);
        /* 1v1 bots carry extra per-tick aim noise (hand shake) on top of the base jitter */
        float jy = duelish ? 1.2f : 0.35f, jp = duelish ? 0.8f : 0.25f;
        float sy = cs2_clampf(ey * 0.35f, -15.0f, 15.0f) + cs2_rng_range(rng, -jy, jy);
        float spt = cs2_clampf(ep * 0.35f, -10.0f, 10.0f) + cs2_rng_range(rng, -jp, jp);
        out->delta_yaw = -sy;
        out->delta_pitch = spt;
        float tol = 1.5f + 400.0f / (dist + 100.0f);
        int aimed = fabsf(ey) < tol && fabsf(ep) < tol;
        float spd = sqrtf(p->vel[0] * p->vel[0] + p->vel[1] * p->vel[1]);
        float vr = p->vel[0] * rt.x + p->vel[1] * rt.y;
        float vf = p->vel[0] * fw.x + p->vel[1] * fw.y;
        const int mid = dist >= 300.0f && dist <= 900.0f;
        /* strafe-peek phase: flips every 29 ticks (~0.45 s), offset per bot */
        const float peek = ((((env->tick + i * 11) / 29) & 1) ? 1.0f : -1.0f);
        if (aimed && react >= cs2_bot_reaction_ticks(env, i)) {
            float punch = fabsf(p->aim_punch_pitch) + fabsf(p->aim_punch_yaw);
            int burst_ok = (int)cs2_recoil_index(p) < 4 || punch < 0.8f;
            /* utility on contact: long-range sighting, low per-tick chance; the counts cap it per round */
            int util = 0;
            if (dist > 550.0f && p->fire_cooldown <= 0.0f && (p->smoke_count > 0 || p->flash_count > 0) &&
                (cs2_rng_u32(rng) & 63u) == 0u)
                util = p->smoke_count > 0 ? CS2_BTN_THROW_SMOKE : CS2_BTN_THROW_FLASH;
            if (util) {
                out->buttons |= (uint32_t)util;
            } else if (p->he_count > 0 && dist > 400.0f && dist < 1100.0f && p->fire_cooldown <= 0.0f) {
                out->buttons |= CS2_BTN_THROW_HE;   /* open a mid-range fight with the HE */
            } else if (dist < 700.0f && !burst_ok && p->duck_amount < 0.5f) {
                out->move_right = peek;             /* between bursts: strafe-peek to dodge, then counter-strafe */
            } else {
                /* counter-strafe: press opposite to current velocity, then shoot once slow */
                out->move_right = vr > 30.0f ? -1.0f : (vr < -30.0f ? 1.0f : 0.0f);
                out->move_fwd = vf > 30.0f ? -1.0f : (vf < -30.0f ? 1.0f : 0.0f);
                if (spd < w->max_speed * CS2_DUCK_SPEED_FACTOR && burst_ok && p->clip > 0) out->buttons |= CS2_BTN_ATTACK;
                /* crouch-spray at mid range with automatics once the spray is going */
                if (mid && w->full_auto && (int)cs2_recoil_index(p) >= 2) out->buttons |= CS2_BTN_DUCK;
            }
        } else if (spd > 65.0f && mid) {
            /* acquiring at mid range while fast: brake + crouch so the first shot is accurate */
            out->move_right = vr > 30.0f ? -1.0f : (vr < -30.0f ? 1.0f : 0.0f);
            out->move_fwd = vf > 30.0f ? -1.0f : (vf < -30.0f ? 1.0f : 0.0f);
            out->buttons |= CS2_BTN_DUCK;
        } else {
            out->move_right = dist < 700.0f ? peek : ((((env->tick >> 5) + i) & 1) ? 1.0f : -1.0f);
        }
        if (p->clip == 0) out->buttons |= CS2_BTN_RELOAD;
        return;
    }
    cs2_bot_set_react(p, 0);
    if (blind) {   /* flashed: back off, strafe, sweep */
        out->move_fwd = -1.0f;
        out->move_right = (((env->tick >> 4) + i) & 1) ? 1.0f : -1.0f;
        out->delta_yaw = cs2_rng_range(rng, -3.0f, 3.0f);
        return;
    }
    /* navigation target: objective (bomb modes) or the nearest enemy */
    CS2V3 pos = v3_ld(p->pos);
    CS2V3 tgt = pos;
    int have = 0, use = 0, hold = 0, goal = -1;
    const int nav = cs2_nav_valid(map);
    if (objective) {
        if (env->bomb_planted) {
            tgt = v3_ld(env->bomb_pos); have = 1;
            float dx = tgt.x - pos.x, dy = tgt.y - pos.y;
            if (p->team == 1) { if (dx * dx + dy * dy < 48.0f * 48.0f) use = 1; }
            else if (dx * dx + dy * dy < 300.0f * 300.0f) hold = 1;   /* T guards the planted C4 */
            if (nav) goal = cs2_nav_find_area(map, tgt.x, tgt.y, tgt.z);
        } else if (p->team == 0) {
            tgt = cs2_site_center(map, env->bomb_site); have = 1;
            if (cs2_in_site(map, env->bomb_site, p->pos)) use = 1;
            if (nav) goal = env->bomb_site == 0 ? (int)map->hdr.site_a_nav : (int)map->hdr.site_b_nav;
        } else {
            int site = p->nav_goal_site & 1;   /* CT defends its assigned site */
            tgt = cs2_site_center(map, site); have = 1;
            if (cs2_in_site(map, site, p->pos)) hold = 1;
            if (nav) goal = site == 0 ? (int)map->hdr.site_a_nav : (int)map->hdr.site_b_nav;
        }
    }
    if (!have && e >= 0) {
        tgt = v3_ld(env->players[e].pos); have = 1;
        if (nav) goal = cs2_nav_find_area(map, tgt.x, tgt.y, tgt.z);
    }
    if (nav && goal >= (int)map->hdr.num_nav_areas) goal = -1;
    if (!have) {
        out->delta_yaw = -cs2_rng_range(rng, -2.0f, 2.0f);
        out->move_fwd = 1.0f;
    } else {
        CS2V3 wp = tgt;
        int hop = -1;
        if (nav && goal >= 0) {   /* real .nav shortest path: steer at the next-hop area (with lookahead) */
            float w3[3];
            hop = cs2_nav_next_waypoint(map, pos.x, pos.y, pos.z, (uint16_t)goal, w3);
            if (hop >= 0 && hop != goal) wp = v3_ld(w3);
        }
        CS2V3 dd = v3_sub(wp, pos);
        CS2V3 dg = v3_sub(tgt, pos);
        float gd = sqrtf(dg.x * dg.x + dg.y * dg.y);
        float dyaw = cs2_atan2f(dd.y, dd.x) * CS2_RAD2DEG;
        CS2V3 knee = v3(pos.x, pos.y, pos.z + 20.0f);
        if (nav && goal >= 0) {
            /* obstacle recovery only when momentarily stuck; the .nav waypoint stays the heading */
            float hspd = sqrtf(p->vel[0] * p->vel[0] + p->vel[1] * p->vel[1]);
            /* .nav jump-up link: the next area's floor is above step height (dust2 T spawn -> B has a 44 u
             * ledge) and the bot stands at its edge -> jump (apex 57 u) and keep pushing toward the waypoint */
            if (hop >= 0 && !hold && !use && (p->flags & CS2_FL_ONGROUND)) {
                const CS2NavArea* ha = &map->nav_areas[hop];
                float climb = ha->min_z - pos.z;
                float ex = fmaxf(fmaxf(ha->bmin[0] - pos.x, pos.x - ha->bmax[0]), 0.0f);
                float ey = fmaxf(fmaxf(ha->bmin[1] - pos.y, pos.y - ha->bmax[1]), 0.0f);
                if (climb > CS2_STEP_SIZE && climb < 56.0f && ex * ex + ey * ey < 40.0f * 40.0f && hspd < 120.0f)
                    out->buttons |= CS2_BTN_JUMP;
            }
            if (hspd < 30.0f && !hold && !use && gd > 40.0f) {
                float f0 = cs2_probe(map, knee, p->yaw, 96.0f);
                if (f0 < 48.0f) {
                    float fl = cs2_probe(map, knee, p->yaw + 45.0f, 96.0f);
                    float fr = cs2_probe(map, knee, p->yaw - 45.0f, 96.0f);
                    out->move_right = fl >= fr ? -1.0f : 1.0f;
                    float fh = cs2_probe(map, v3(pos.x, pos.y, pos.z + 56.0f), p->yaw, 96.0f);
                    if (fh > 64.0f) out->buttons |= CS2_BTN_JUMP;
                }
            }
        } else {
            /* map without a baked .nav: raycast steering */
            float f0 = cs2_probe(map, knee, p->yaw, 96.0f);
            if (f0 < 48.0f) {
                float fl = cs2_probe(map, knee, p->yaw + 45.0f, 96.0f);
                float fr = cs2_probe(map, knee, p->yaw - 45.0f, 96.0f);
                dyaw = p->yaw + (fl >= fr ? 60.0f : -60.0f);
                float fh = cs2_probe(map, v3(pos.x, pos.y, pos.z + 56.0f), p->yaw, 96.0f);
                if (fh > 64.0f) out->buttons |= CS2_BTN_JUMP;
            }
            if (cs2_rng_u32(rng) % 256u == 0u) out->buttons |= CS2_BTN_JUMP;
        }
        float err = cs2_wrap180(dyaw - p->yaw);
        float turn = cs2_clampf(err * 0.25f, -10.0f, 10.0f);
        out->delta_yaw = hold ? ((((env->tick >> 6) + i) & 1) ? 2.0f : -2.0f) : -turn;   /* hold: sweep */
        out->delta_pitch = cs2_clampf(-p->pitch * 0.2f, -5.0f, 5.0f);
        if (gd > 40.0f && !use && !hold) out->move_fwd = fabsf(err) < 60.0f ? 1.0f : 0.3f;

        /* tactical utility (bomb modes) */
        if (objective && p->fire_cooldown <= 0.0f && !use) {
            float bdx = env->bomb_pos[0] - pos.x, bdy = env->bomb_pos[1] - pos.y;
            float bd = sqrtf(bdx * bdx + bdy * bdy);
            if (p->team == 0 && !env->bomb_planted && p->smoke_count > 0 && cs2_in_site(map, env->bomb_site, p->pos)) {
                /* T entering the site: lob a smoke ahead (pitch up to -15 first) */
                if (p->pitch > -15.0f) out->delta_pitch = -5.0f; else out->buttons |= CS2_BTN_THROW_SMOKE;
            } else if (p->team == 0 && !env->bomb_planted && p->flash_count > 0 && e >= 0 && dist < 1000.0f) {
                /* T: enemy close but unseen -> pop-flash ahead (then the own-flash turn-away kicks in) */
                if (p->pitch > -30.0f) out->delta_pitch = -6.0f; else out->buttons |= CS2_BTN_THROW_FLASH;
            } else if (p->team == 1 && env->bomb_planted && p->molotov_count > 0 && bd > 300.0f && bd < 900.0f &&
                       cs2_has_los(env, map, eye, v3(env->bomb_pos[0], env->bomb_pos[1], env->bomb_pos[2] + 8.0f))) {
                /* CT retake: molotov the planted C4 */
                float er = cs2_bot_face(p, eye, v3(env->bomb_pos[0], env->bomb_pos[1], env->bomb_pos[2] + 8.0f), 10.0f, out);
                out->move_fwd = 0.0f;
                if (er < 4.0f) out->buttons |= CS2_BTN_THROW_MOLOTOV;
            } else if (p->team == 1 && env->bomb_planted && p->flash_count > 0 && bd >= 900.0f && bd < 1600.0f) {
                /* CT retake: pop-flash toward the site */
                if (p->pitch > -30.0f) out->delta_pitch = -6.0f; else out->buttons |= CS2_BTN_THROW_FLASH;
            }
        }
    }
    if (use) out->buttons |= CS2_BTN_USE;
    if (p->clip < w->max_clip / 3 && p->reserve > 0) out->buttons |= CS2_BTN_RELOAD;
}

/* =========================================================================
 * Discrete action decoder (24 tactical actions + 4 grenade throws = CS2_NUM_DISCRETE_ACTIONS 28)
 * ========================================================================= */
CS2_FN CS2Action cs2_decode_discrete_action(int act_id) {
    CS2Action a;
    a.move_fwd = 0.0f; a.move_right = 0.0f; a.delta_yaw = 0.0f; a.delta_pitch = 0.0f;
    a.buttons = 0u; a.weapon_req = 0;
    switch (act_id) {
        case 1:  a.move_fwd = 1.0f; break;
        case 2:  a.move_fwd = 1.0f;  a.move_right = 1.0f; break;
        case 3:  a.move_right = 1.0f; break;
        case 4:  a.move_fwd = -1.0f; a.move_right = 1.0f; break;
        case 5:  a.move_fwd = -1.0f; break;
        case 6:  a.move_fwd = -1.0f; a.move_right = -1.0f; break;
        case 7:  a.move_right = -1.0f; break;
        case 8:  a.move_fwd = 1.0f;  a.move_right = -1.0f; break;
        case 9:  a.delta_yaw = -6.0f; break;
        case 10: a.delta_yaw = 6.0f; break;
        case 11: a.delta_yaw = -18.0f; break;
        case 12: a.delta_yaw = 18.0f; break;
        case 13: a.delta_pitch = -4.0f; break;
        case 14: a.delta_pitch = 4.0f; break;
        case 15: a.buttons = CS2_BTN_ATTACK; break;
        case 16: a.move_fwd = 1.0f; a.buttons = CS2_BTN_ATTACK; break;
        case 17: a.move_right = -1.0f; a.buttons = CS2_BTN_ATTACK; break;
        case 18: a.move_right = 1.0f; a.buttons = CS2_BTN_ATTACK; break;
        case 19: a.buttons = CS2_BTN_DUCK | CS2_BTN_ATTACK; break;
        case 20: a.move_fwd = 1.0f; a.buttons = CS2_BTN_JUMP; break;
        case 21: a.buttons = CS2_BTN_RELOAD; break;
        case 22: a.delta_yaw = -2.0f; a.buttons = CS2_BTN_ATTACK; break;
        case 23: a.delta_yaw = 2.0f; a.buttons = CS2_BTN_ATTACK; break;
        case 24: a.buttons = CS2_BTN_THROW_HE; break;
        case 25: a.buttons = CS2_BTN_THROW_FLASH; break;
        case 26: a.buttons = CS2_BTN_THROW_SMOKE; break;
        case 27: a.buttons = CS2_BTN_THROW_MOLOTOV; break;
        default: break;
    }
    return a;
}

/* =========================================================================
 * Observations
 * ========================================================================= */
CS2_FN void cs2_extract_legal_obs(const CS2EnvState* env, float* o) {
    const CS2PlayerState* p = &env->players[env->controlled_idx];
    float s, c;
    cs2_sincosf(p->yaw * CS2_DEG2RAD, &s, &c);
    o[0] = (float)p->hp * 0.01f;
    o[1] = (float)p->armor * 0.01f;
    o[2] = (float)p->clip * (1.0f / 30.0f);
    o[3] = p->vel[0] * (1.0f / 320.0f);
    o[4] = p->vel[1] * (1.0f / 320.0f);
    o[5] = p->flash_alpha;   /* own flash blindness (the player sees the white-out); vel.z dropped */
    o[6] = s;
    o[7] = c;
    o[8] = p->pitch * (1.0f / 90.0f);
    o[9] = (p->flags & CS2_FL_ONGROUND) ? 1.0f : 0.0f;
    o[10] = p->duck_amount;
    o[11] = p->fire_cooldown;
    o[12] = p->reload_timer;
    o[13] = (float)p->weapon_id * (1.0f / 7.0f);
    o[14] = env->bomb_planted ? 1.0f : 0.0f;
    o[15] = (float)p->hit_marker_ttl * (1.0f / (float)CS2_HITMARK_TTL);
}

CS2_FN void cs2_extract_priv_obs(const CS2EnvState* env, const CS2Map* map, float* o) {
    cs2_extract_legal_obs(env, o);
    int ci = env->controlled_idx;
    const CS2PlayerState* p = &env->players[ci];
    for (int k = 16; k < 32; ++k) o[k] = 0.0f;
    float dist;
    int e = cs2_nearest_enemy(env, ci, &dist);
    if (e >= 0) {
        const CS2PlayerState* q = &env->players[e];
        CS2V3 rel = v3(q->pos[0] - p->pos[0], q->pos[1] - p->pos[1], q->pos[2] - p->pos[2]);
        o[16] = rel.x * 0.001f; o[17] = rel.y * 0.001f; o[18] = rel.z * 0.001f;
        o[19] = dist * (1.0f / 2000.0f);
        CS2V3 eye = cs2_eye_pos(p);
        CS2V3 tq = v3(q->pos[0], q->pos[1], q->pos[2] + 46.0f);
        float dy, dp;
        cs2_vector_angles(v3_sub(tq, eye), &dy, &dp);
        o[20] = cs2_wrap180(dy - p->yaw) * (1.0f / 180.0f);
        o[21] = (dp - p->pitch) * (1.0f / 90.0f);
        o[22] = cs2_has_los(env, map, eye, tq) ? 1.0f : 0.0f;   /* world + smoke */
        o[23] = (float)q->hp * 0.01f;
    }
    o[24] = p->pos[0] * (1.0f / 2000.0f);
    o[25] = p->pos[1] * (1.0f / 2000.0f);
    o[26] = p->pos[2] * (1.0f / 2000.0f);
    CS2V3 pa = cs2_site_center(map, 0), pb = cs2_site_center(map, 1);
    o[27] = v3_len(v3_sub(pa, v3_ld(p->pos))) * (1.0f / 2000.0f);
    o[28] = v3_len(v3_sub(pb, v3_ld(p->pos))) * (1.0f / 2000.0f);
    int al = 0, en = 0;
    for (int j = 0; j < env->num_players; ++j) {
        if (j == ci || !env->players[j].alive) continue;
        if (env->players[j].team == p->team) al++; else en++;
    }
    o[29] = (float)al * 0.2f;
    o[30] = (float)en * 0.2f;
    o[31] = env->max_ticks > 0 ? (float)env->tick / (float)env->max_ticks : 0.0f;
}

