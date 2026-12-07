/* FaceEngine.cpp - see FaceEngine.hpp. */
#include "FaceEngine.hpp"

#include <cstring>

void FaceEngine::init(uint32_t now_ms, uint32_t seed)
{
    face_engine_init(&eng_, now_ms, seed);
}

void FaceEngine::set(uint32_t now_ms, uint8_t emotion, uint8_t intensity, uint16_t blend_ms, int8_t gaze_x,
                     int8_t gaze_y, uint8_t flags)
{
    face_engine_set(&eng_, now_ms, emotion, intensity, blend_ms, gaze_x, gaze_y, flags);
}

void FaceEngine::params(uint32_t now_ms, uint16_t blend_ms, int n, const uint8_t *ids, const float *values)
{
    face_engine_params(&eng_, now_ms, blend_ms, n, ids, values);
}

void FaceEngine::track_add(uint32_t stream_id, const face_key_t *keys, int n)
{
    face_engine_track_add(&eng_, stream_id, keys, n); // plays when the motion stream with this id runs
}

bool FaceEngine::step(uint32_t now_ms, bool streaming, uint32_t stream_id, uint32_t stream_pos_ms, bool force,
                      uint16_t *px, int stride, face_rect_t *rendered)
{
    face_engine_track_sync(&eng_, now_ms, streaming, stream_id, stream_pos_ms);
    face_frame_t f;
    face_engine_frame(&eng_, now_ms, &f);
    if (!force && memcmp(&f, &last_frame_, sizeof(f)) == 0) return false;
    face_rect_t nb = face_sdf_bbox(&f);
    face_rect_t r = force ? nb : face_rect_union(last_bbox_, nb);
    last_frame_ = f;
    last_bbox_ = nb;
    if (face_rect_empty(r)) return false;
    face_sdf_render_rgb565be(&f, r, px, stride);
    *rendered = r;
    return true;
}

face_rect_t FaceEngine::render(const face_frame_t &f, uint16_t *px, int stride)
{
    face_rect_t r = face_sdf_bbox(&f);
    face_sdf_render_rgb565be(&f, r, px, stride);
    return r;
}
