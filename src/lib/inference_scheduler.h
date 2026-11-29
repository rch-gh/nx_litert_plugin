// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

#include "config.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

/**
 * Coordinates inference execution across all DeviceAgent instances so multiple
 * cameras share CPU cores without thread oversubscription and serialize access
 * to a single USB Coral EdgeTPU fairly in FIFO order.
 */
class InferenceScheduler
{
public:
    class ScopedSlot
    {
    public:
        ScopedSlot(const ScopedSlot&) = delete;
        ScopedSlot& operator=(const ScopedSlot&) = delete;

        ScopedSlot(ScopedSlot&& other) noexcept
            : m_gate(other.m_gate)
        {
            other.m_gate = nullptr;
        }

        ~ScopedSlot()
        {
            if (m_gate)
                m_gate->release();
        }

    private:
        friend class InferenceScheduler;
        struct QueueGate;
        explicit ScopedSlot(QueueGate* gate) : m_gate(gate) {}
        QueueGate* m_gate = nullptr;
    };

    static InferenceScheduler& instance()
    {
        static InferenceScheduler scheduler;
        return scheduler;
    }

    ScopedSlot acquire(Accelerator accelerator, int perCameraThreadCount)
    {
        if (accelerator == Accelerator::edgetpu)
        {
            m_edgeTpuGate.acquire(1);
            return ScopedSlot(&m_edgeTpuGate);
        }

        const int totalCores = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
        const int threadsPerJob = perCameraThreadCount > 0
            ? std::min(perCameraThreadCount, totalCores)
            : totalCores;
        const size_t maxConcurrentCpu = static_cast<size_t>(
            std::max(1, totalCores / std::max(1, threadsPerJob)));

        m_cpuGate.acquire(maxConcurrentCpu);
        return ScopedSlot(&m_cpuGate);
    }

private:
    struct ScopedSlot::QueueGate
    {
        std::mutex mutex;
        std::condition_variable cv;
        uint64_t nextTicket = 0;
        uint64_t nowServing = 0;
        size_t activeCount = 0;

        void acquire(size_t maxConcurrent)
        {
            std::unique_lock<std::mutex> lock(mutex);
            const uint64_t myTicket = nextTicket++;
            cv.wait(lock, [&] {
                return myTicket == nowServing && activeCount < maxConcurrent;
            });
            ++nowServing;
            ++activeCount;
            cv.notify_all();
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
