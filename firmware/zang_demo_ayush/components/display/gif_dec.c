/* gif_dec.c - GIF decoder, see gif_dec.h. */
#include "gif_dec.h"

#include <string.h>

static inline uint16_t rgb565(uint8_t r, uint8_t g, uint8_t b)
{
    return (uint16_t)(((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3));
}

static inline int rd16(const uint8_t *p)
{
    return p[0] | (p[1] << 8);
}

/** Palette of n RGB triples at p -> RGB565. */
static void load_palette(uint16_t *out, const uint8_t *p, int n)
{
    for (int i = 0; i < n; i++)
        out[i] = rgb565(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
}

int gif_open(gif_t *g, const uint8_t *data, size_t len)
{
    memset(g, 0, sizeof(*g));
    if (!data || len < 13 || (memcmp(data, "GIF89a", 6) != 0 && memcmp(data, "GIF87a", 6) != 0)) return GIF_ERR_FORMAT;
    g->data = data;
    g->len = len;
    g->width = rd16(data + 6);
    g->height = rd16(data + 8);
    uint8_t flags = data[10];
    g->bg_index = data[11];
    if (g->width <= 0 || g->height <= 0) return GIF_ERR_FORMAT;
    size_t pos = 13;
    if (flags & 0x80)
    {
        g->gct_n = 2 << (flags & 7);
        if (pos + 3u * (size_t)g->gct_n > len) return GIF_ERR_DATA;
        load_palette(g->gct565, data + pos, g->gct_n);
        pos += 3u * (size_t)g->gct_n;
    }
    g->first_pos = g->pos = pos;
    return GIF_OK;
}

void gif_attach(gif_t *g, uint16_t *canvas, uint16_t *backup)
{
    g->canvas = canvas;
    g->backup = backup;
    gif_rewind(g);
}

void gif_rewind(gif_t *g)
{
    g->pos = g->first_pos;
    g->prev_disposal = 0;
    g->frames = 0;
    if (g->canvas) memset(g->canvas, 0, gif_canvas_bytes(g));
}

/** Reader over the data sub-blocks of an image. */
typedef struct
{
    const uint8_t *d;
    size_t len, pos;
    int left;     // bytes left in the current sub-block
    uint32_t acc; // bit accumulator
    int nbits;
    int eof;
} bits_t;

static int next_byte(bits_t *b)
{
    while (b->left == 0)
    {
        if (b->pos >= b->len) return -1;
        b->left = b->d[b->pos++];
        if (b->left == 0)
        {
            b->eof = 1; // terminator consumed
            return -1;
        }
    }
    if (b->pos >= b->len) return -1;
    b->left--;
    return b->d[b->pos++];
}

static int get_code(bits_t *b, int size)
{
    while (b->nbits < size)
    {
        int c = next_byte(b);
        if (c < 0) return -1;
        b->acc |= (uint32_t)c << b->nbits;
        b->nbits += 8;
    }
    int code = (int)(b->acc & ((1u << size) - 1));
    b->acc >>= size;
    b->nbits -= size;
    return code;
}

/** Skip sub-blocks up to and including the terminator. Returns the new position or (size_t)-1. */
static size_t skip_blocks(const uint8_t *d, size_t len, size_t pos)
{
    while (pos < len)
    {
        size_t n = d[pos++];
        if (n == 0) return pos;
        pos += n;
    }
    return (size_t)-1;
}

static void dispose_prev(gif_t *g)
{
    if (g->prev_disposal == 2)
    {
        for (int y = g->prev_y; y < g->prev_y + g->prev_h; y++)
        {
            if (y < 0 || y >= g->height) continue;
            for (int x = g->prev_x; x < g->prev_x + g->prev_w; x++)
                if (x >= 0 && x < g->width) g->canvas[y * g->width + x] = g->prev_bg;
        }
    }
    else if (g->prev_disposal == 3 && g->backup)
    {
        memcpy(g->canvas, g->backup, gif_canvas_bytes(g));
    }
}

static int interlace_row(int pass_row, int h, int *rows_done_pass, int *pass)
{
    // rows of pass 0: 0,8,16..; pass 1: 4,12..; pass 2: 2,6,..; pass 3: 1,3,..
    static const int start[4] = {0, 4, 2, 1}, step[4] = {8, 8, 4, 2};
    (void)pass_row;
    int y = start[*pass] + step[*pass] * (*rows_done_pass);
    while (y >= h && *pass < 3)
    {
        (*pass)++;
        *rows_done_pass = 0;
        y = start[*pass];
    }
    (*rows_done_pass)++;
    return y;
}

/** Decode the LZW data of one image into the canvas. */
static int decode_image(gif_t *g, size_t pos, int fx, int fy, int fw, int fh, int interlaced, const uint16_t *pal,
                        int transp, size_t *end_pos)
{
    if (pos >= g->len) return GIF_ERR_DATA;
    int min_size = g->data[pos++];
    if (min_size < 2 || min_size > 11) return GIF_ERR_DATA;
    bits_t b = {g->data, g->len, pos, 0, 0, 0, 0};
    const int clear = 1 << min_size, eoi = clear + 1;
    int size = min_size + 1, next = eoi + 1, prev = -1;
    uint8_t first = 0;
    int x = 0, row = 0, pass = 0, rows_pass = 0, y = interlaced ? interlace_row(0, fh, &rows_pass, &pass) : 0;
    int err = GIF_OK;
    for (int i = 0; i < clear; i++)
    {
        g->prefix[i] = 0xFFFF;
        g->suffix[i] = (uint8_t)i;
    }
    while (row < fh)
    {
        int code = get_code(&b, size);
        if (code < 0)
        {
            if (!b.eof) err = GIF_ERR_DATA; // data ended before all rows: a clean terminator keeps the partial picture
            break;
        }
        if (code == clear)
        {
            size = min_size + 1;
            next = eoi + 1;
            prev = -1;
            continue;
        }
        if (code == eoi) break;
        int sp = 0;
        int cur = code;
        if (prev < 0)
        {
            if (code >= clear)
            {
                err = GIF_ERR_DATA;
                break;
            }
            first = (uint8_t)code;
            g->stack[sp++] = first;
        }
        else
        {
            if (code > next || (code == next && next >= 4096))
            {
                err = GIF_ERR_DATA;
                break;
            }
            if (code == next)
            {
                g->stack[sp++] = first; // KwKwK: the new string ends with its own first byte
                cur = prev;
            }
            while (cur >= clear)
            {
                if (sp >= 4096)
                {
                    err = GIF_ERR_DATA;
                    break;
                }
                g->stack[sp++] = g->suffix[cur];
                cur = g->prefix[cur];
                if (cur == 0xFFFF)
                {
                    err = GIF_ERR_DATA;
                    break;
                }
            }
            if (err) break;
            first = g->suffix[cur];
            g->stack[sp++] = first;
            if (next < 4096)
            {
                g->prefix[next] = (uint16_t)prev;
                g->suffix[next] = first;
                next++;
                if (next == (1 << size) && size < 12) size++;
            }
        }
        prev = code;
        // the stack holds the string reversed
        while (sp > 0 && row < fh)
        {
            uint8_t idx = g->stack[--sp];
            if (x < fw)
            {
                int cx = fx + x, cy = fy + y;
                if ((int)idx != transp && cx >= 0 && cx < g->width && cy >= 0 && cy < g->height)
                    g->canvas[cy * g->width + cx] = pal[idx];
            }
            if (++x >= fw)
            {
                x = 0;
                row++;
                if (interlaced)
                    y = interlace_row(row, fh, &rows_pass, &pass);
                else
                    y = row;
            }
        }
    }
    // consume what is left of the image data (also after an early EOI or a full image)
    size_t p = b.pos;
    if (b.left > 0) p += (size_t)b.left;
    size_t e = b.eof ? b.pos : skip_blocks(g->data, g->len, p);
    if (e == (size_t)-1)
    {
        if (err == GIF_OK && row >= fh) e = g->len; // truncated terminator only: the picture is complete
        else
            return err ? err : GIF_ERR_DATA;
    }
    *end_pos = e;
    return err;
}

int gif_next_frame(gif_t *g, int *delay_ms)
{
    if (!g->canvas) return GIF_ERR_STATE;
    int delay_cs = 0, transp = -1, disposal = 0;
    const uint8_t *d = g->data;
    size_t pos = g->pos;
    while (pos < g->len)
    {
        uint8_t blk = d[pos++];
        if (blk == 0x3B) // trailer
        {
            g->pos = g->len;
            return GIF_END;
        }
        if (blk == 0x21) // extension
        {
            if (pos >= g->len) return GIF_ERR_DATA;
            uint8_t label = d[pos++];
            if (label == 0xF9 && pos + 5 < g->len && d[pos] == 4) // graphic control
            {
                disposal = (d[pos + 1] >> 2) & 7;
                delay_cs = rd16(d + pos + 2);
                transp = (d[pos + 1] & 1) ? d[pos + 4] : -1;
            }
            pos = skip_blocks(d, g->len, pos);
            if (pos == (size_t)-1) return GIF_ERR_DATA;
            continue;
        }
        if (blk != 0x2C) return GIF_ERR_DATA;
        // image descriptor
        if (pos + 9 > g->len) return GIF_ERR_DATA;
        int fx = rd16(d + pos), fy = rd16(d + pos + 2), fw = rd16(d + pos + 4), fh = rd16(d + pos + 6);
        uint8_t fl = d[pos + 8];
        pos += 9;
        uint16_t lct565[256];
        const uint16_t *pal = g->gct565;
        int pal_n = g->gct_n;
        if (fl & 0x80)
        {
            pal_n = 2 << (fl & 7);
            if (pos + 3u * (size_t)pal_n > g->len) return GIF_ERR_DATA;
            load_palette(lct565, d + pos, pal_n);
            pos += 3u * (size_t)pal_n;
            pal = lct565;
        }
        if (pal_n == 0) return GIF_ERR_DATA;
        uint16_t full[256];
        if (pal_n < 256) // indices past the palette: black
        {
            memcpy(full, pal, (size_t)pal_n * 2);
            memset(full + pal_n, 0, (size_t)(256 - pal_n) * 2);
            pal = full;
        }
        dispose_prev(g);
        if (disposal == 3 && g->backup) memcpy(g->backup, g->canvas, gif_canvas_bytes(g));
        // background for this frame's own disposal 2: transparent GIFs clear to black, others to the bg colour
        uint16_t bg = 0;
        if (transp < 0 && g->gct_n > g->bg_index) bg = g->gct565[g->bg_index];
        size_t end = pos;
        int err = decode_image(g, pos, fx, fy, fw, fh, (fl & 0x40) != 0, pal, transp, &end);
        g->prev_disposal = disposal;
        g->prev_x = fx;
        g->prev_y = fy;
        g->prev_w = fw;
        g->prev_h = fh;
        g->prev_bg = bg;
        if (err != GIF_OK)
        {
            g->pos = g->len;
            return err;
        }
        g->pos = end;
        g->frames++;
        if (delay_ms) *delay_ms = delay_cs < 2 ? 100 : delay_cs * 10;
        return GIF_FRAME;
    }
    g->pos = g->len;
    return GIF_END;
}
