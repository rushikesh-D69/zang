/* Board.cpp - pin validation/report and shared board resources. */
#include "Board.hpp"

#include "driver/gpio.h"
#include "esp_adc/adc_cali_scheme.h"
#include "esp_check.h"
#include "esp_log.h"

static const char *TAG = "board";

namespace
{
constexpr int P4_GPIO_MAX = 54;

bool pin_is_risky(int gpio, const char **why)
{
    if (gpio >= 24 && gpio <= 27)
    {
        *why = "USB pin (USB-Serial-JTAG / FS OTG)";
        return true;
    }
    if (gpio >= 34 && gpio <= 38)
    {
        *why = "strapping pin (boot mode / UART0)";
        return true;
    }
    return false;
}
} // namespace

void Board::log_pins()
{
    int assigned = 0;
#if CONFIG_ZANG_BOARD_QUAD_FRONT
    ESP_LOGI(TAG, "---- board: Quad Robot Front v0.0.1 (menuconfig -> Zang board pins) ----");
#else
    ESP_LOGI(TAG, "---- board: Zang v0.0.1 (menuconfig -> Zang board pins) ----");
#endif
    for (size_t i = 0; i < BOARD_PIN_COUNT; i++)
    {
        const board_pin_t *p = &board_pin_table[i];
        if (p->gpio >= 0)
        {
            assigned++;
            ESP_LOGI(TAG, "  %-8s %-14s GPIO%d", p->group, p->name, p->gpio);
        }
        else
        {
            ESP_LOGI(TAG, "  %-8s %-14s --", p->group, p->name);
        }
    }
    ESP_LOGI(TAG, "---- %d of %d pins assigned ----", assigned, BOARD_PIN_COUNT);
}

esp_err_t Board::init()
{
    log_pins();
    i2c_lock_ = xSemaphoreCreateMutexStatic(&i2c_lock_buf_);
    ESP_RETURN_ON_FALSE(i2c_lock_, ESP_ERR_NO_MEM, TAG, "lock");
    bool conflict = false;
    for (size_t i = 0; i < BOARD_PIN_COUNT; i++)
    {
        const board_pin_t *a = &board_pin_table[i];
        if (a->gpio < 0) continue;
        if (a->gpio > P4_GPIO_MAX)
        {
            ESP_LOGE(TAG, "%s = GPIO%d is out of range (0..%d)", a->name, a->gpio, P4_GPIO_MAX);
            conflict = true;
        }
        const char *why = nullptr;
        if (pin_is_risky(a->gpio, &why)) ESP_LOGW(TAG, "%s = GPIO%d is a %s", a->name, a->gpio, why);
        for (size_t j = i + 1; j < BOARD_PIN_COUNT; j++)
        {
            if (board_pin_table[j].gpio == a->gpio)
            {
                ESP_LOGE(TAG, "GPIO%d assigned twice: %s and %s", a->gpio, a->name, board_pin_table[j].name);
                conflict = true;
            }
        }
    }
    if (conflict) return ESP_ERR_INVALID_STATE;

    if (BOARD_PIN_SERVO_PWR_EN >= 0)
    { // servo power starts OFF; motion turns it on after calibration is loaded
        gpio_config_t io = {.pin_bit_mask = BOARD_BIT(BOARD_PIN_SERVO_PWR_EN), .mode = GPIO_MODE_OUTPUT};
        ESP_RETURN_ON_ERROR(gpio_config(&io), TAG, "servo pwr gpio");
        servo_pwr_ready_ = true;
        servo_power(false);
    }
    // PWM header (Quad front): PWM_7 and PWM_3 are UART serial servo buses (hands and pelvis/legs)
    // and must not be driven low (UART idles high). The remaining unused hobby PWM lines are held low.
    const int pwm[] = {BOARD_PIN_PWM_1, BOARD_PIN_PWM_2, BOARD_PIN_PWM_4,
                       BOARD_PIN_PWM_5, BOARD_PIN_PWM_6, BOARD_PIN_PWM_8};
    for (int gpio : pwm)
    {
        if (gpio < 0) continue;
        gpio_config_t io = {.pin_bit_mask = BOARD_BIT(gpio), .mode = GPIO_MODE_OUTPUT};
        ESP_RETURN_ON_ERROR(gpio_config(&io), TAG, "pwm idle gpio");
        gpio_set_level(static_cast<gpio_num_t>(gpio), 0);
    }
    if (BOARD_PIN_BTN_ESTOP >= 0)
    {
        gpio_config_t io = {
            .pin_bit_mask = BOARD_BIT(BOARD_PIN_BTN_ESTOP), .mode = GPIO_MODE_INPUT, .pull_up_en = GPIO_PULLUP_ENABLE};
        ESP_RETURN_ON_ERROR(gpio_config(&io), TAG, "estop gpio");
    }
    return ESP_OK;
}

esp_err_t Board::i2c_bus(i2c_master_bus_handle_t *out)
{
    ESP_RETURN_ON_FALSE(out && i2c_lock_, ESP_ERR_INVALID_ARG, TAG, "bad arg / board not initialised");
    if (BOARD_PIN_I2C_SDA < 0 || BOARD_PIN_I2C_SCL < 0) return ESP_ERR_NOT_SUPPORTED;
    xSemaphoreTake(i2c_lock_, portMAX_DELAY);
    esp_err_t err = ESP_OK;
    if (!i2c_bus_)
    {
        i2c_master_bus_config_t cfg = {};
        cfg.i2c_port = CONFIG_ZANG_I2C_PORT;
        cfg.sda_io_num = static_cast<gpio_num_t>(BOARD_PIN_I2C_SDA);
        cfg.scl_io_num = static_cast<gpio_num_t>(BOARD_PIN_I2C_SCL);
        cfg.clk_source = I2C_CLK_SRC_DEFAULT;
        cfg.glitch_ignore_cnt = 7;
        cfg.flags.enable_internal_pullup = true;
        err = i2c_new_master_bus(&cfg, &i2c_bus_);
    }
    xSemaphoreGive(i2c_lock_);
    *out = i2c_bus_;
    return err;
}

esp_err_t Board::servo_power(bool on)
{
    if (!servo_pwr_ready_) return ESP_OK;
#if CONFIG_ZANG_SERVO_PWR_ACTIVE_HIGH
    int level = on ? 1 : 0;
#else
    int level = on ? 0 : 1;
#endif
    return gpio_set_level(static_cast<gpio_num_t>(BOARD_PIN_SERVO_PWR_EN), level);
}

bool Board::estop_pressed() const
{
    if (BOARD_PIN_BTN_ESTOP < 0) return false;
    return gpio_get_level(static_cast<gpio_num_t>(BOARD_PIN_BTN_ESTOP)) == 0;
}

// ------------------------------------------------------------------ battery

bool Board::vbat_adc_init()
{
    adc_tried_ = true;
    adc_unit_t unit;
    if (adc_oneshot_io_to_channel(BOARD_PIN_VBAT_ADC, &unit, &adc_chan_) != ESP_OK)
    {
        ESP_LOGW(TAG, "VBAT_ADC GPIO%d is not an ADC pin", BOARD_PIN_VBAT_ADC);
        return false;
    }
    adc_oneshot_unit_init_cfg_t ucfg = {};
    ucfg.unit_id = unit;
    if (adc_oneshot_new_unit(&ucfg, &adc_) != ESP_OK) return false;
    adc_oneshot_chan_cfg_t ccfg = {};
    ccfg.atten = ADC_ATTEN_DB_12;
    ccfg.bitwidth = ADC_BITWIDTH_DEFAULT;
    if (adc_oneshot_config_channel(adc_, adc_chan_, &ccfg) != ESP_OK) return false;
#if ADC_CALI_SCHEME_CURVE_FITTING_SUPPORTED
    adc_cali_curve_fitting_config_t cc = {};
    cc.unit_id = unit;
    cc.chan = adc_chan_;
    cc.atten = ADC_ATTEN_DB_12;
    cc.bitwidth = ADC_BITWIDTH_DEFAULT;
    if (adc_cali_create_scheme_curve_fitting(&cc, &adc_cali_) != ESP_OK) adc_cali_ = nullptr;
#endif
    return true;
}

uint16_t Board::vbat_mv()
{
    if (BOARD_PIN_VBAT_ADC < 0) return 0;
    if (!adc_ && (adc_tried_ || !vbat_adc_init())) return 0;
    int raw = 0, mv = 0;
    if (adc_oneshot_read(adc_, adc_chan_, &raw) != ESP_OK) return 0;
    if (!adc_cali_ || adc_cali_raw_to_voltage(adc_cali_, raw, &mv) != ESP_OK) mv = raw * 3300 / 4095;
    long v = (long)mv * CONFIG_ZANG_VBAT_DIVIDER_X1000 / 1000;
    return (uint16_t)(v > 65535 ? 65535 : v);
}
