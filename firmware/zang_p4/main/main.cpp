/*
 * Zang P4 firmware entry point. Only wiring here: every driver is a module in components/ and is optional.
 * A driver whose pins are unassigned (or whose hardware is absent) is skipped; the robot still boots.
 * The modules are function-local statics so they live in internal RAM for the whole run (task stacks are members).
 */
#include "App.hpp"
#include "Board.hpp"
#include "esp_log.h"
#include "nvs_flash.h"
#include "Motion.hpp"
#include "ServoBus.hpp"
#include "zlink.h"
#if CONFIG_ZANG_DEMO
#include "Demo.hpp"
#endif

static const char *TAG = "main";

static void init_nvs()
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND)
    {
        ESP_LOGW(TAG, "NVS layout changed: erasing (calibration must be redone)");
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);
}

/** Log a module that did not come up (the robot still boots without it). True if it is running. */
static bool try_init(const char *what, esp_err_t err)
{
    if (err != ESP_OK) ESP_LOGW(TAG, "%s: %s", what, esp_err_to_name(err));
    return err == ESP_OK;
}

extern "C" void app_main(void)
{
#if CONFIG_ZANG_DEMO
    ESP_LOGI(TAG, "Zang P4 DEMO firmware (" ROBOT_NAME ", %d joints, board v0.0.1)", ROBOT_N_JOINTS);
#else
    ESP_LOGI(TAG, "Zang P4 firmware (" ROBOT_NAME ", %d joints, board v0.0.1)", ROBOT_N_JOINTS);
#endif
    init_nvs();
    static Board board;
    static Storage storage;
    static Imu imu(board);
    static Net net;
    static Audio audio;
    static Camera camera(board);
    static Display display;
    static LinkServer link(ZLINK_UDP_PORT, ZLINK_TCP_PORT);
    App::Config ctx;
    ctx.net = &net;
    ctx.link = &link;
    ctx.storage = &storage;
    ctx.board = &board;
    ctx.board_ok = board.init() == ESP_OK;
    if (!ctx.board_ok) ESP_LOGE(TAG, "board pin conflict: drivers skipped, robot stays in ESTOP");

    if (ctx.board_ok)
    {
        try_init("storage", storage.init());
        if (try_init("display", display.init())) ctx.display = &display;
#if CONFIG_ZANG_LCD_SELF_TEST
        if (ctx.display) display.self_test(nullptr);
#endif
        if (try_init("audio", audio.init())) ctx.audio = &audio;
        if (try_init("camera", camera.init())) ctx.camera = &camera;
        if (try_init("imu", imu.init())) ctx.imu = &imu;
    }

#if CONFIG_ZANG_SERVO_DIAG
    if (ctx.board_ok) ServoBus::hunt(30); // before the buses are set up: which pin do the servos answer on?
#endif
    static ServoBus servo_bus(ServoBus::default_config());
    ServoBus *bus = nullptr;
    if (ctx.board_ok && try_init("servo bus", servo_bus.init())) bus = &servo_bus;
#if CONFIG_ZANG_SERVO_DIAG
    if (bus) servo_bus.diagnose(30);
#endif
    static Motion motion(board, bus, ctx.audio ? Audio::clock_entry : nullptr, ctx.audio);
    if (try_init("motion", motion.init())) ctx.motion = &motion;
#if CONFIG_ZANG_DEMO
    static Demo demo(Demo::Deps{ctx.motion, ctx.audio, ctx.display});
    ctx.ext = &demo;
#endif
    static App app(ctx);

    // The application (USB link, display, demo) comes first: Wi-Fi start-up can take ~25 s when the C2 does not answer
    // (unflashed), and nothing else should wait for it.
    try_init("app", app.init());
#if CONFIG_ZANG_DEMO
    try_init("demo", demo.init(&app));
#endif
    const bool wifi_up = try_init("wifi", net.init());
    if (net.stack_up()) try_init("link sockets", link.start_net());
    if (wifi_up && net.wait_connected(15000) == ESP_OK)
    {
        char ip[16];
        net.ip_str(ip, sizeof(ip));
        ESP_LOGI(TAG, "ready: ZLink on %s UDP %d / TCP %d", ip, ZLINK_UDP_PORT, ZLINK_TCP_PORT);
    }
    else
    {
        ESP_LOGW(TAG, "wifi: no IP (C2 not flashed or not answering? ZLink over USB still works). "
                      "Set CONFIG_ZANG_NET_QUIET_HOSTED=n to see the ESP-Hosted driver's errors");
    }
}
