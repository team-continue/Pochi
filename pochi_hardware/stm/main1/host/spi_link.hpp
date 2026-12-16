#pragma once

// Cyclic SPI master for the main_1 STM32: one thread exchanges a frame every
// period, independent of whoever reads the state or writes the command.
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "state.hpp"

namespace main1::host {

// One full-duplex transaction. Returns false and fills `error` on failure.
class Transport {
public:
    virtual ~Transport() = default;
    virtual bool transfer(const cycle::Frame &tx, cycle::Frame &rx, std::string &error) = 0;
};

std::unique_ptr<Transport> open_spidev(const std::string &device, uint32_t speed_hz);

struct Config {
    int64_t period_ns = 10'000'000;
    // The STM prepares its next frame while CS is high; never start sooner.
    int64_t min_idle_ns = 5'000'000;
    int rt_priority = 0;           // > 0: run the thread SCHED_FIFO at this priority
    std::size_t frame_log = 1024;  // Raw frames kept for take_frames()
};

struct Stats {
    uint64_t cycles = 0, valid_states = 0, invalid_states = 0, transfer_errors = 0;
    uint64_t late_cycles = 0, dropped_states = 0, dropped_frames = 0;
    double state_hz = 0, rtt_ms = 0, max_late_ms = 0;
    int64_t last_state_ns = 0;  // CLOCK_MONOTONIC of the newest valid state, 0 = never
    bool realtime = false;
    std::string last_error;
};

struct Echo {
    uint64_t revision = 0;
    int64_t sent_ns = 0, echo_ns = 0;
};

struct FrameRecord {
    int64_t wall_ns = 0, received_ns = 0;
    cycle::Frame frame{};
};

class SpiLink {
public:
    using Targets = std::array<motor::Target, cycle::kMotors>;

    SpiLink(std::unique_ptr<Transport> transport, Config config = {});
    ~SpiLink();
    SpiLink(const SpiLink &) = delete;
    SpiLink &operator=(const SpiLink &) = delete;

    void start();
    void stop();
    bool running() const { return running_.load(); }
    // Exchange exactly one frame from the calling thread (tests, no thread running).
    void step(int64_t now_ns);

    // Targets are joint angles after the host offsets. A change of a non-zero
    // enable mask is sent as enable = 0 first, until the STM confirms that it
    // is disarmed: the firmware only arms after an accepted zero command and
    // disarms everything when the mask changes. Returns the command revision.
    uint64_t set_command(const Targets &targets, uint16_t enable);
    // Latched STOP: every frame carries the firmware STOP flag until cleared.
    void set_stop(bool stop);
    // Ask the firmware to freeze the targets of the armed motors (see
    // MotorBus::hold). Nothing but set_command(.., 0) or STOP ends it.
    void request_hold();
    // Explicit torque-off: enable = 0 with the release flag, which also ends a
    // hold that an earlier link (or the firmware itself) started.
    void release();
    // After this CLOCK_MONOTONIC time the link requests a hold and latches the
    // timeout, even if the caller is stuck. 0 disables the deadline. Once the
    // torque is off, the latch keeps it off until reset_timeout().
    void set_deadline(int64_t deadline_ns);
    bool timeout_latched() const;
    void reset_timeout();
    // Host joint-zero corrections [rad]; rejected while any motor is requested.
    bool set_offsets(const Offsets &offsets);
    Offsets offsets() const;
    void set_leds(uint8_t first, uint8_t second);

    bool latest(State &state, int64_t &received_ns, cycle::Frame *raw = nullptr) const;
    uint16_t requested_enable() const;
    Stats stats() const;
    std::vector<Echo> take_echoes();
    std::vector<FrameRecord> take_frames();

private:
    struct Pending {
        uint64_t revision;
        uint16_t sequence;
        int64_t sent_ns;
    };

    void run();
    void exchange(int64_t now_ns);

    std::unique_ptr<Transport> transport_;
    const Config config_;
    std::thread thread_;
    std::atomic<bool> running_{false};

    mutable std::mutex mutex_;
    // Command side.
    Targets targets_{};
    uint16_t want_enable_ = 0;
    bool stop_ = false, arming_ = false, timeout_latched_ = false;
    bool arm_zero_sent_ = false;
    // hold_: a hold was requested. release_: the caller turned the torque off,
    // which a zero command from a link that was only just started is not.
    bool hold_ = false, release_ = false;
    uint16_t arm_zero_sequence_ = 0;
    int64_t deadline_ns_ = 0;
    uint64_t revision_ = 0, sent_revision_ = 0;
    uint16_t sequence_ = 0;
    cycle::LedLevels leds_{};
    Offsets offsets_{};
    std::deque<Pending> pending_;
    std::vector<Echo> echoes_;
    // State side.
    bool have_state_ = false;
    State state_{};
    cycle::Frame raw_{};
    int64_t received_ns_ = 0;
    std::deque<FrameRecord> frames_;
    Stats stats_{};
    uint16_t previous_sequence_ = 0;
};

}  // namespace main1::host
