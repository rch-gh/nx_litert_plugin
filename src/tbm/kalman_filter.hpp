// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "tbm_types.hpp"

namespace tbm {

namespace detail {

constexpr float kStdWeightPos = 1.0f / 20.0f;
constexpr float kStdWeightVelInit = 2.0f;
constexpr float kStdWeightVelProcess = 1.0f;

inline bool invert4x4(const std::array<float, 16>& m, std::array<float, 16>& invOut) {
    std::array<float, 16> a = m;
    std::array<float, 16> inv{};
    for (int i = 0; i < 4; ++i)
        inv[i * 4 + i] = 1.0f;

    for (int col = 0; col < 4; ++col) {
        int pivotRow = col;
        float maxVal = std::fabs(a[col * 4 + col]);
        for (int row = col + 1; row < 4; ++row) {
            const float val = std::fabs(a[row * 4 + col]);
            if (val > maxVal) {
                maxVal = val;
                pivotRow = row;
            }
        }
        if (maxVal < 1e-8f)
            return false;

        if (pivotRow != col) {
            for (int k = 0; k < 4; ++k) {
                std::swap(a[col * 4 + k], a[pivotRow * 4 + k]);
                std::swap(inv[col * 4 + k], inv[pivotRow * 4 + k]);
            }
        }

        const float invPivot = 1.0f / a[col * 4 + col];
        for (int k = 0; k < 4; ++k) {
            a[col * 4 + k] *= invPivot;
            inv[col * 4 + k] *= invPivot;
        }

        for (int row = 0; row < 4; ++row) {
            if (row == col)
                continue;
            const float factor = a[row * 4 + col];
            if (factor == 0.0f)
                continue;
            for (int k = 0; k < 4; ++k) {
                a[row * 4 + k] -= factor * a[col * 4 + k];
                inv[row * 4 + k] -= factor * inv[col * 4 + k];
            }
        }
    }

    invOut = inv;
    return true;
}

} // namespace detail

/**
 * 8-state continuous-time (dt-aware) Kalman filter for bounding boxes,
 * following BoT-SORT's direct [cx, cy, w, h, vx, vy, vw, vh] parameterization.
 */
class KalmanBoxFilter {
public:
    KalmanBoxFilter() = default;

    inline void init(const Rect& r) {
        const float w = std::max(1.0f, static_cast<float>(r.width));
        const float h = std::max(1.0f, static_cast<float>(r.height));
        const float cx = static_cast<float>(r.x) + 0.5f * w;
        const float cy = static_cast<float>(r.y) + 0.5f * h;

        x_ = {cx, cy, w, h, 0.0f, 0.0f, 0.0f, 0.0f};
        P_.fill(0.0f);

        const float spx = std::max(0.25f, 2.0f * detail::kStdWeightPos * w);
        const float spy = std::max(0.25f, 2.0f * detail::kStdWeightPos * h);
        const float svx = std::max(0.5f, detail::kStdWeightVelInit * w);
        const float svy = std::max(0.5f, detail::kStdWeightVelInit * h);

        P_[0 * 8 + 0] = spx * spx;
        P_[1 * 8 + 1] = spy * spy;
        P_[2 * 8 + 2] = spx * spx;
        P_[3 * 8 + 3] = spy * spy;
        P_[4 * 8 + 4] = svx * svx;
        P_[5 * 8 + 5] = svy * svy;
        P_[6 * 8 + 6] = svx * svx;
        P_[7 * 8 + 7] = svy * svy;

        initialized_ = true;
    }

    inline void predict(float dt_sec, bool coasting = false) {
        if (!initialized_)
            return;

        const float dt = std::clamp(dt_sec, 0.001f, 2.0f);
        const float damp = coasting ? std::exp(-0.8f * dt) : 1.0f;

        for (int i = 0; i < 4; ++i) {
            x_[i] += x_[i + 4] * dt;
            x_[i + 4] *= damp;
        }
        x_[2] = std::max(1.0f, x_[2]);
        x_[3] = std::max(1.0f, x_[3]);

        // P' = F * P * F^T + Q, where F = [I4, dt*I4; 0, damp*I4].
        std::array<float, 64> FP{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 8; ++j) {
                FP[i * 8 + j] = P_[i * 8 + j] + dt * P_[(i + 4) * 8 + j];
                FP[(i + 4) * 8 + j] = damp * P_[(i + 4) * 8 + j];
            }
        }

        std::array<float, 64> nextP{};
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                nextP[i * 8 + j] = FP[i * 8 + j] + dt * FP[i * 8 + (j + 4)];
                nextP[i * 8 + (j + 4)] = damp * FP[i * 8 + (j + 4)];
            }
        }

        const float w = x_[2];
        const float h = x_[3];
        const float sqrtDt = std::sqrt(dt);
        const float qpx = std::max(0.25f, detail::kStdWeightPos * w) * sqrtDt;
        const float qpy = std::max(0.25f, detail::kStdWeightPos * h) * sqrtDt;
        const float qvx = std::max(0.5f, detail::kStdWeightVelProcess * w) * sqrtDt;
        const float qvy = std::max(0.5f, detail::kStdWeightVelProcess * h) * sqrtDt;

        nextP[0 * 8 + 0] += qpx * qpx;
        nextP[1 * 8 + 1] += qpy * qpy;
        nextP[2 * 8 + 2] += qpx * qpx;
        nextP[3 * 8 + 3] += qpy * qpy;
        nextP[4 * 8 + 4] += qvx * qvx;
        nextP[5 * 8 + 5] += qvy * qvy;
        nextP[6 * 8 + 6] += qvx * qvx;
        nextP[7 * 8 + 7] += qvy * qvy;

        P_ = nextP;
    }

    inline void update(const Rect& r, float meas_noise_scale = 1.0f) {
        if (!initialized_) {
            init(r);
            return;
        }

        const float mw = std::max(1.0f, static_cast<float>(r.width));
        const float mh = std::max(1.0f, static_cast<float>(r.height));
        const float mcx = static_cast<float>(r.x) + 0.5f * mw;
        const float mcy = static_cast<float>(r.y) + 0.5f * mh;

        const std::array<float, 4> y = {
            mcx - x_[0],
            mcy - x_[1],
            mw - x_[2],
            mh - x_[3],
        };

        const float w = std::max(1.0f, x_[2]);
        const float h = std::max(1.0f, x_[3]);
        const float noise_scale = std::max(1.0f, meas_noise_scale);
        const float rx = std::max(0.25f, detail::kStdWeightPos * w) * noise_scale;
        const float ry = std::max(0.25f, detail::kStdWeightPos * h) * noise_scale;

        std::array<float, 16> S{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j)
                S[i * 4 + j] = P_[i * 8 + j];
        }
        S[0 * 4 + 0] += rx * rx;
        S[1 * 4 + 1] += ry * ry;
        S[2 * 4 + 2] += rx * rx;
        S[3 * 4 + 3] += ry * ry;

        std::array<float, 16> Sinv{};
        if (!detail::invert4x4(S, Sinv))
            return;

        // K = P[:, 0:4] * S^-1  (8x4)
        std::array<float, 32> K{};
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k)
                    sum += P_[i * 8 + k] * Sinv[k * 4 + j];
                K[i * 4 + j] = sum;
            }
        }

        for (int i = 0; i < 8; ++i) {
            float dx = 0.0f;
            for (int j = 0; j < 4; ++j)
                dx += K[i * 4 + j] * y[j];
            x_[i] += dx;
        }
        x_[2] = std::max(1.0f, x_[2]);
        x_[3] = std::max(1.0f, x_[3]);

        // P = (I - K * H) * P, then symmetrize.
        std::array<float, 64> nextP = P_;
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                float khp = 0.0f;
                for (int k = 0; k < 4; ++k)
                    khp += K[i * 4 + k] * P_[k * 8 + j];
                nextP[i * 8 + j] -= khp;
            }
        }

        for (int i = 0; i < 8; ++i) {
            for (int j = i; j < 8; ++j) {
                const float avg = 0.5f * (nextP[i * 8 + j] + nextP[j * 8 + i]);
                P_[i * 8 + j] = avg;
                P_[j * 8 + i] = avg;
            }
        }
    }

    bool isInitialized() const { return initialized_; }

    /**
     * Computes the inverse 4x4 innovation covariance S^-1 = (H*P*H^T + R)^-1
     * so Mahalanobis distance can be evaluated across many detections per track.
     */
    inline bool computeInnovationInverse(
        std::array<float, 16>& sInvOut,
        float meas_noise_scale = 1.0f) const {
        if (!initialized_)
            return false;
        const float w = std::max(1.0f, x_[2]);
        const float h = std::max(1.0f, x_[3]);
        const float noise_scale = std::max(1.0f, meas_noise_scale);
        const float rx = std::max(0.25f, detail::kStdWeightPos * w) * noise_scale;
        const float ry = std::max(0.25f, detail::kStdWeightPos * h) * noise_scale;

        std::array<float, 16> S{};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j)
                S[i * 4 + j] = P_[i * 8 + j];
        }
        S[0 * 4 + 0] += rx * rx;
        S[1 * 4 + 1] += ry * ry;
        S[2 * 4 + 2] += rx * rx;
        S[3 * 4 + 3] += ry * ry;
        return detail::invert4x4(S, sInvOut);
    }

    /**
     * Computes squared 4D Mahalanobis distance d^2 = y^T * S^-1 * y (chi-square, 4 DoF:
     * 95% = 9.4877, 99% = 13.2767, 99.9% = 18.4668).
     */
    inline float mahalanobisDistanceSq(
        const Rect& r,
        const std::array<float, 16>& sInv) const {
        const float mw = std::max(1.0f, static_cast<float>(r.width));
        const float mh = std::max(1.0f, static_cast<float>(r.height));
        const float mcx = static_cast<float>(r.x) + 0.5f * mw;
        const float mcy = static_cast<float>(r.y) + 0.5f * mh;
        const std::array<float, 4> y = {
            mcx - x_[0],
            mcy - x_[1],
            mw - x_[2],
            mh - x_[3],
        };
        float d2 = 0.0f;
        for (int i = 0; i < 4; ++i) {
            float row = 0.0f;
            for (int j = 0; j < 4; ++j)
                row += sInv[i * 4 + j] * y[j];
            d2 += y[i] * row;
        }
        return d2;
    }

    inline Rect rect() const {
        const int w = std::max(1, static_cast<int>(std::lround(x_[2])));
        const int h = std::max(1, static_cast<int>(std::lround(x_[3])));
        const int x = static_cast<int>(std::lround(x_[0] - 0.5f * static_cast<float>(w)));
        const int y = static_cast<int>(std::lround(x_[1] - 0.5f * static_cast<float>(h)));
        return Rect(x, y, w, h);
    }

private:
    bool initialized_ = false;
    std::array<float, 8> x_{};
    std::array<float, 64> P_{};
};

} // namespace tbm
