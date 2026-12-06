#include "spi_link.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <stdexcept>

#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace main1::host {
namespace {

constexpr std::size_t kMaxEchoes = 256;

int64_t clock_ns(clockid_t clock)
{
    timespec ts{};
    clock_gettime(clock, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

class Spidev final : public Transport {
public:
    Spidev(const std::string &device, uint32_t speed_hz) : speed_hz_(speed_hz)
    {
        fd_ = ::open(device.c_str(), O_RDWR | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error(device + ": " + std::strerror(errno));
        uint8_t mode = SPI_MODE_0, bits = 8;
        if (ioctl(fd_, SPI_IOC_WR_MODE, &mode) < 0 || ioctl(fd_, SPI_IOC_WR_BITS_PER_WORD, &bits) < 0 ||
            ioctl(fd_, SPI_IOC_WR_MAX_SPEED_HZ, &speed_hz_) < 0) {
            const std::string message = device + ": " + std::strerror(errno);
            ::close(fd_);
            throw std::runtime_error(message);
        }
    }
    ~Spidev() override { ::close(fd_); }

    bool transfer(const cycle::Frame &tx, cycle::Frame &rx, std::string &error) override
    {
        spi_ioc_transfer request{};
        request.tx_buf = reinterpret_cast<uintptr_t>(tx.data());
        request.rx_buf = reinterpret_cast<uintptr_t>(rx.data());
        request.len = static_cast<uint32_t>(tx.size());
        request.speed_hz = speed_hz_;
        request.bits_per_word = 8;
        if (ioctl(fd_, SPI_IOC_MESSAGE(1), &request) < 0) {
            error = std::string("spidev transfer: ") + std::strerror(errno);
            return false;
        }
        return true;
    }

private:
    int fd_ = -1;
    uint32_t speed_hz_;
};

}  // namespace

std::unique_ptr<Transport> open_spidev(const std::string &device, uint32_t speed_hz)
{
    return std::make_unique<Spidev>(device, speed_hz);
}

SpiLink::SpiLink(std::unique_ptr<Transport> transport, Config config)
    : transport_(std::move(transport)), config_(config)
{
}

SpiLink::~SpiLink() { stop(); }

void SpiLink::start()
{
    if (running_.exchange(true)) return;
    thread_ = std::thread([this] { run(); });
}

void SpiLink::stop()
{
    if (!running_.exchange(false)) return;
    if (thread_.joinable()) thread_.join();
}

void SpiLink::run()
{
    if (config_.rt_priority > 0) {
        sched_param param{};
        param.sched_priority = config_.rt_priority;
        // Without the rtprio limit this fails and the thread stays on the normal
        // scheduler; that is reported by stats.realtime, it is not a link error.
        const bool ok = sched_setscheduler(0, SCHED_FIFO, &param) == 0;
        std::lock_guard lock(mutex_);
        stats_.realtime = ok;
    }
    int64_t deadline = clock_ns(CLOCK_MONOTONIC);
    while (running_.load()) {
        const timespec wake{deadline / 1'000'000'000, deadline % 1'000'000'000};
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake, nullptr);
        const auto started = clock_ns(CLOCK_MONOTONIC);
        if (const auto late = started - deadline; late > config_.period_ns / 2) {
            std::lock_guard lock(mutex_);
            ++stats_.late_cycles;
            stats_.max_late_ms = std::max(stats_.max_late_ms, late / 1e6);
        }
        exchange(started);
        // Next slot on the period grid that still leaves the STM its idle time.
        const auto finished = clock_ns(CLOCK_MONOTONIC);
        deadline += config_.period_ns;
        if (const auto shortfall = finished + config_.min_idle_ns - deadline; shortfall > 0) {
            deadline += ((shortfall + config_.period_ns - 1) / config_.period_ns) * config_.period_ns;
        }
    }
    // Stopping the link is an explicit torque-off: leave with one zero command
    // that also ends a hold. (A link that dies instead leaves the STM holding.)
    {
        std::lock_guard lock(mutex_);
        want_enable_ = 0;
        arming_ = hold_ = false;
        release_ = true;
    }
    exchange(clock_ns(CLOCK_MONOTONIC));
}

void SpiLink::step(int64_t now_ns) { exchange(now_ns); }

void SpiLink::exchange(int64_t now_ns)
{
    cycle::Frame tx{}, rx{};
    Offsets offsets{};
    {
        std::lock_guard lock(mutex_);
        if (deadline_ns_ != 0 && now_ns > deadline_ns_) {
            deadline_ns_ = 0;
            timeout_latched_ = true;
        }
        if (timeout_latched_ && want_enable_ != 0 && !hold_) {
            // The caller went silent: freeze instead of dropping the robot.
            hold_ = true;
            ++revision_;
        }
        cycle::Command command{};
        command.sequence = ++sequence_;
        command.stop = stop_;
        command.leds = leds_;
        command.targets = targets_;
        for (std::size_t i = 0; i < cycle::kMotors; ++i) command.targets[i].q += offsets_[i];
        if (want_enable_ != 0 && arming_) {
            if (!arm_zero_sent_) {
                arm_zero_sent_ = true;
                arm_zero_sequence_ = command.sequence;
            }
        } else {
            command.enable = stop_ ? 0 : want_enable_;
        }
        command.hold = hold_ && command.enable != 0;
        command.release = release_ && command.enable == 0;
        cycle::encode_command(tx, command, layout::kJointLimits);
        if (sent_revision_ != revision_) {
            sent_revision_ = revision_;
            pending_.push_back({revision_, command.sequence, now_ns});
            while (pending_.size() > kMaxEchoes) pending_.pop_front();
        }
        offsets = offsets_;
        ++stats_.cycles;
    }

    std::string error;
    const bool transferred = transport_->transfer(tx, rx, error);
    const auto received_ns = clock_ns(CLOCK_MONOTONIC);
    State state{};
    const bool valid = transferred && decode_state(rx, offsets, state);

    std::lock_guard lock(mutex_);
    if (!transferred) {
        ++stats_.transfer_errors;
        stats_.last_error = error;
        return;
    }
    if (!valid) {
        ++stats_.invalid_states;
        stats_.last_error = "invalid state frame (CRC, version or direction)";
        return;
    }
    if (have_state_) {
        const auto skipped = static_cast<uint16_t>(state.sequence - previous_sequence_);
        if (skipped > 1 && skipped < 0x8000) stats_.dropped_states += skipped - 1;
        if (stats_.last_state_ns != 0 && received_ns > stats_.last_state_ns) {
            const double hz = 1e9 / static_cast<double>(received_ns - stats_.last_state_ns);
            stats_.state_hz = stats_.state_hz == 0 ? hz : stats_.state_hz * 0.9 + hz * 0.1;
        }
    }
    previous_sequence_ = state.sequence;
    have_state_ = true;
    state_ = state;
    raw_ = rx;
    received_ns_ = received_ns;
    stats_.last_state_ns = received_ns;
    ++stats_.valid_states;

    // The STM confirmed a zero command and is disarmed: release the new mask.
    if (arming_ && arm_zero_sent_ && (state.flags & cycle::kHaveCommand) &&
        static_cast<uint16_t>(state.accepted_command - arm_zero_sequence_) < 0x8000 &&
        !(state.flags & cycle::kRequireZero) && state.selected == 0 && state.enabled == 0) {
        arming_ = false;
    }
    if (state.flags & cycle::kHaveCommand) {
        while (!pending_.empty() &&
               static_cast<uint16_t>(state.accepted_command - pending_.front().sequence) < 0x8000) {
            const auto &done = pending_.front();
            echoes_.push_back({done.revision, done.sent_ns, received_ns});
            stats_.rtt_ms = (received_ns - done.sent_ns) / 1e6;
            pending_.pop_front();
        }
        if (echoes_.size() > kMaxEchoes) {
            echoes_.erase(echoes_.begin(), echoes_.end() - kMaxEchoes);
        }
    }
    if (config_.frame_log != 0) {
        if (frames_.size() >= config_.frame_log) {
            frames_.pop_front();
            ++stats_.dropped_frames;
        }
        frames_.push_back({clock_ns(CLOCK_REALTIME), received_ns, rx});
    }
}

uint64_t SpiLink::set_command(const Targets &targets, uint16_t enable)
{
    std::lock_guard lock(mutex_);
    enable &= cycle::kAll;
    if (enable == 0) {
        if (want_enable_ != 0) release_ = true;  // On to off is a torque-off.
        hold_ = false;
    } else if (hold_) {
        enable = want_enable_;  // Frozen: only torque-off is accepted.
    } else if (timeout_latched_) {
        enable = 0;
    } else {
        release_ = false;
    }
    if (enable != want_enable_) {
        arming_ = enable != 0;
        arm_zero_sent_ = false;
    }
    targets_ = targets;
    want_enable_ = enable;
    return ++revision_;
}

void SpiLink::set_stop(bool stop)
{
    std::lock_guard lock(mutex_);
    stop_ = stop;
    if (stop) {
        want_enable_ = 0;
        arming_ = hold_ = false;
        ++revision_;
    }
}

void SpiLink::release()
{
    std::lock_guard lock(mutex_);
    want_enable_ = 0;
    arming_ = hold_ = false;
    release_ = true;
    ++revision_;
}

void SpiLink::request_hold()
{
    std::lock_guard lock(mutex_);
    if (want_enable_ != 0 && !hold_) {
        hold_ = true;
        ++revision_;
    }
}

void SpiLink::set_deadline(int64_t deadline_ns)
{
    std::lock_guard lock(mutex_);
    deadline_ns_ = deadline_ns;
}

bool SpiLink::timeout_latched() const
{
    std::lock_guard lock(mutex_);
    return timeout_latched_;
}

void SpiLink::reset_timeout()
{
    std::lock_guard lock(mutex_);
    timeout_latched_ = false;
}

bool SpiLink::set_offsets(const Offsets &offsets)
{
    std::lock_guard lock(mutex_);
    if (want_enable_ != 0) return false;
    offsets_ = offsets;
    return true;
}

Offsets SpiLink::offsets() const
{
    std::lock_guard lock(mutex_);
    return offsets_;
}

void SpiLink::set_leds(uint8_t first, uint8_t second)
{
    std::lock_guard lock(mutex_);
    leds_ = {first, second};
}

bool SpiLink::latest(State &state, int64_t &received_ns, cycle::Frame *raw) const
{
    std::lock_guard lock(mutex_);
    if (!have_state_) return false;
    state = state_;
    received_ns = received_ns_;
    if (raw != nullptr) *raw = raw_;
    return true;
}

uint16_t SpiLink::requested_enable() const
{
    std::lock_guard lock(mutex_);
    return want_enable_;
}

Stats SpiLink::stats() const
{
    std::lock_guard lock(mutex_);
    return stats_;
}

std::vector<Echo> SpiLink::take_echoes()
{
    std::lock_guard lock(mutex_);
    std::vector<Echo> out;
    out.swap(echoes_);
    return out;
}

std::vector<FrameRecord> SpiLink::take_frames()
{
    std::lock_guard lock(mutex_);
    std::vector<FrameRecord> out(frames_.begin(), frames_.end());
    frames_.clear();
    return out;
}

}  // namespace main1::host
