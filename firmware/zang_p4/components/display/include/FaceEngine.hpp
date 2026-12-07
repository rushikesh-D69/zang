/*
 * FaceEngine.hpp - the face as seen by the display task: animation state (face_engine.c: blends, idle blink/gaze,
 * talking, FACE_TRACK) plus the SDF renderer (face_sdf.c) and the dirty-region bookkeeping.
 * Owned and used by the display task only; no locking. The pure C cores underneath are host-tested.
 */
#pragma once

#include <cstdint>
#include "face_engine.h"
#include "face_sdf.h"

class FaceEngine
{
public:
    FaceEngine() = default;
    ~FaceEngine() = default;
    FaceEngine(const FaceEngine &) = delete;
    FaceEngine &operator=(const FaceEngine &) = delete;

    void init(uint32_t now_ms, uint32_t seed);

    void set(uint32_t now_ms, uint8_t emotion, uint8_t intensity, uint16_t blend_ms, int8_t gaze_x, int8_t gaze_y,
             uint8_t flags);
    void params(uint32_t now_ms, uint16_t blend_ms, int n, const uint8_t *ids, const float *values);
    /** Keys for stream_id (appended when the id equals the stored one, else replaced). */
    void track_add(uint32_t stream_id, const face_key_t *keys, int n);

    /**
     * One animation step. Renders into px (the panel framebuffer at the face origin, `stride` pixels per line) only
     * the union of the previous and the new bounding box, and only if the frame changed (or `force`).
     * @param streaming/stream_id/stream_pos_ms the motion stream clock (FACE_TRACK)
     * @return true if pixels were written; *rendered is that rectangle in face coordinates.
     */
    bool step(uint32_t now_ms, bool streaming, uint32_t stream_id, uint32_t stream_pos_ms, bool force, uint16_t *px,
              int stride, face_rect_t *rendered);

    /** Render a frame without the animation (self-test). Returns the rectangle written. */
    face_rect_t render(const face_frame_t &f, uint16_t *px, int stride);

    uint8_t emotion() const { return eng_.emotion; }

private:
    face_engine_t eng_ = {};
    face_frame_t last_frame_ = {};
    face_rect_t last_bbox_ = {};
};
