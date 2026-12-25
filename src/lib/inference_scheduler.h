// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>

#include "config.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

/**
 * Coordinates inference execution across all DeviceAgent instances so multiple
 * cameras share CPU cores without thread oversubscription and serialize access
 * to a single USB Coral EdgeTPU fairly in FIFO order, with bounded wait
 * backpressure to avoid stalling Nx Server frame delivery under burst load.
 */
class InferenceScheduler
{
public:
    static constexpr std::chrono::milliseconds kDefaultMaxWait{50};

    class ScopedSlot
    {
    public:
        ScopedSlot() noexcept = default;
        ScopedSlot(const ScopedSlot&) = delete;
        ScopedSlot& operator=(const ScopedSlot&) = delete;

        ScopedSlot(ScopedSlot&& other) noexcept
            : m_gate(other.m_gate)
        {
            other.m_gate = nullptr;
        }

        ScopedSlot& operator=(ScopedSlot&& other) noexcept
        {
            if (this != &other)
            {
                if (m_gate)
                    m_gate->release();
                m_gate = other.m_gate;
                other.m_gate = nullptr;
            }
            return *this;
        }

        ~ScopedSlot()
        {
            if (m_gate)
                m_gate->release();
        }

        explicit operator bool() const noexcept { return m_gate != nullptr; }

    private:
        friend class InferenceScheduler;
        struct QueueGate;
        explicit ScopedSlot(QueueGate* gate) noexcept : m_gate(gate) {}
        QueueGate* m_gate = nullptr;
    };

    static InferenceScheduler& instance()
    {
        static InferenceScheduler scheduler;
        return scheduler;
    }

    ScopedSlot acquire(
        Accelerator accelerator,
        int perCameraThreadCount,
        int priority = 0,
        std::chrono::milliseconds maxWait = kDefaultMaxWait)
    {
        if (accelerator == Accelerator::edgetpu)
        {
            return m_edgeTpuGate.acquire(1, priority, maxWait)
                ? ScopedSlot(&m_edgeTpuGate)
                : ScopedSlot();
        }

        const int totalCores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const int threadsPerJob = perCameraThreadCount > 0
            ? std::min(perCameraThreadCount, totalCores)
            : totalCores;
        const size_t maxConcurrentCpu = static_cast<size_t>(
            std::max(1, totalCores / std::max(1, threadsPerJob)));

        return m_cpuGate.acquire(maxConcurrentCpu, priority, maxWait)
            ? ScopedSlot(&m_cpuGate)
            : ScopedSlot();
    }

private:
    struct ScopedSlot::QueueGate
    {
        struct Waiter
        {
            uint64_t id = 0;
            int priority = 0;
            std::chrono::steady_clock::time_point enqueuedAt{};
        };

        std::mutex mutex;
        std::condition_variable cv;
        uint64_t nextId = 0;
        std::deque<Waiter> waiters;
        size_t activeCount = 0;

        bool isNextWaiter(uint64_t id, std::chrono::steady_clock::time_point now,
            std::chrono::milliseconds agingThreshold) const noexcept
        {
            if (waiters.empty())
                return false;

            const Waiter* best = &waiters.front();
            auto effPrio = [&](const Waiter& w) -> int {
                const bool aged = agingThreshold.count() > 0 &&
                    (now - w.enqueuedAt) >= agingThreshold;
                return w.priority + (aged ? 2 : 0);
            };
            int bestPrio = effPrio(*best);

            for (size_t i = 1; i < waiters.size(); ++i)
            {
                const Waiter& w = waiters[i];
                const int p = effPrio(w);
                if (p > bestPrio || (p == bestPrio && w.id < best->id))
                {
                    best = &w;
                    bestPrio = p;
                }
            }
            return best->id == id;
        }

        bool acquire(size_t maxConcurrent, int priority, std::chrono::milliseconds maxWait)
        {
            std::unique_lock<std::mutex> lock(mutex);
            const uint64_t id = nextId++;
            const auto enqueuedAt = std::chrono::steady_clock::now();
            const auto agingThreshold = std::chrono::milliseconds(
                maxWait.count() > 0 ? std::max<int64_t>(1, maxWait.count() / 2) : 25);
            waiters.push_back(Waiter{id, priority, enqueuedAt});

            auto ready = [&] {
                return activeCount < maxConcurrent &&
                    isNextWaiter(id, std::chrono::steady_clock::now(), agingThreshold);
            };

            const bool ok = (maxWait.count() <= 0)
                ? (cv.wait(lock, ready), true)
                : cv.wait_for(lock, maxWait, ready);

            auto it = std::find_if(waiters.begin(), waiters.end(),
                [id](const Waiter& w) { return w.id == id; });
            if (!ok)
            {
                if (it != waiters.end())
                    waiters.erase(it);
                cv.notify_all();
                return false;
            }

            if (it != waiters.end())
                waiters.erase(it);
            ++activeCount;
            cv.notify_all();
            return true;
        }

        void release()
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (activeCount > 0)
                --activeCount;
            cv.notify_all();
        }
    };

    ScopedSlot::QueueGate m_cpuGate;
    ScopedSlot::QueueGate m_edgeTpuGate;
};

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
