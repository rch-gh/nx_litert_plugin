// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tbm {

#define TBM_CHECK(cond)                                                     \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::ostringstream oss;                                         \
            oss << "TBM check failed: " << #cond << " at " << __FILE__      \
                << ":" << __LINE__;                                         \
            throw std::runtime_error(oss.str());                            \
        }                                                                   \
    } while (false)

#define TBM_CHECK_OP(a, b, op)                                              \
    do {                                                                    \
        if (!((a) op (b))) {                                                \
            std::ostringstream oss;                                         \
            oss << "TBM check failed: " << #a << " " << #op << " " << #b    \
                << " (" << (a) << " vs " << (b) << ") at " << __FILE__      \
                << ":" << __LINE__;                                         \
            throw std::runtime_error(oss.str());                            \
        }                                                                   \
    } while (false)

#define TBM_CHECK_EQ(a, b) TBM_CHECK_OP(a, b, ==)
#define TBM_CHECK_NE(a, b) TBM_CHECK_OP(a, b, !=)
#define TBM_CHECK_LT(a, b) TBM_CHECK_OP(a, b, <)
#define TBM_CHECK_GT(a, b) TBM_CHECK_OP(a, b, >)
#define TBM_CHECK_LE(a, b) TBM_CHECK_OP(a, b, <=)
#define TBM_CHECK_GE(a, b) TBM_CHECK_OP(a, b, >=)

struct Point {
    int x = 0;
    int y = 0;
    Point() = default;
    Point(int x_, int y_) : x(x_), y(y_) {}
    bool operator==(const Point& o) const { return x == o.x && y == o.y; }
    bool operator!=(const Point& o) const { return !(*this == o); }
    Point operator+(const Point& o) const { return {x + o.x, y + o.y}; }
    Point operator-(const Point& o) const { return {x - o.x, y - o.y}; }
};

struct Point2f {
    float x = 0.0f;
    float y = 0.0f;
    Point2f() = default;
    Point2f(float x_, float y_) : x(x_), y(y_) {}
    explicit Point2f(const Point& p) : x(static_cast<float>(p.x)), y(static_cast<float>(p.y)) {}
    Point2f& operator+=(const Point2f& o) {
        x += o.x;
        y += o.y;
        return *this;
    }
    Point2f operator/(float s) const { return {x / s, y / s}; }
};

struct Size {
    int width = 0;
    int height = 0;
    Size() = default;
    Size(int w, int h) : width(w), height(h) {}
    int area() const { return width * height; }
    bool operator==(const Size& o) const { return width == o.width && height == o.height; }
    bool operator!=(const Size& o) const { return !(*this == o); }
};

inline std::ostream& operator<<(std::ostream& os, const Point& p) {
    return os << "(" << p.x << ", " << p.y << ")";
}

inline std::ostream& operator<<(std::ostream& os, const Size& s) {
    return os << s.width << "x" << s.height;
}

struct Vec2f {
    float v[2] = {0.0f, 0.0f};
    Vec2f() = default;
    Vec2f(float v0, float v1) { v[0] = v0; v[1] = v1; }
    float operator[](int i) const { return v[i]; }
    float& operator[](int i) { return v[i]; }
};

struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
    Rect() = default;
    Rect(int x_, int y_, int w_, int h_) : x(x_), y(y_), width(w_), height(h_) {}
    int area() const { return width * height; }
    Size size() const { return {width, height}; }
    bool operator==(const Rect& o) const {
        return x == o.x && y == o.y && width == o.width && height == o.height;
    }
    bool operator!=(const Rect& o) const { return !(*this == o); }
    Rect operator&(const Rect& o) const {
        int x1 = std::max(x, o.x);
        int y1 = std::max(y, o.y);
        int x2 = std::min(x + width, o.x + o.width);
        int y2 = std::min(y + height, o.y + o.height);
        if (x2 <= x1 || y2 <= y1) return Rect();
        return Rect(x1, y1, x2 - x1, y2 - y1);
    }
};

enum class DataType {
    U8,
    S8,
    F32,
};

inline size_t dataTypeSize(DataType dt) {
    switch (dt) {
        case DataType::U8: return 1;
        case DataType::S8: return 1;
        case DataType::F32: return 4;
    }
    return 1;
}

class Mat {
public:
    int rows = 0;
    int cols = 0;
    int channels = 1;
    DataType dtype = DataType::U8;
    size_t step = 0;
    uint8_t* data = nullptr;

    Mat() = default;

    Mat(int rows_, int cols_, DataType dtype_, int channels_ = 1)
        : rows(rows_),
          cols(cols_),
          channels(channels_),
          dtype(dtype_),
          step(static_cast<size_t>(cols_) * channels_ * dataTypeSize(dtype_)) {
        if (rows > 0 && step > 0) {
            storage_ = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(rows) * step, 0);
            data = storage_->data();
        }
    }

    // Non-owning view constructor (e.g., wrapping external frame buffer).
    Mat(int rows_, int cols_, DataType dtype_, int channels_, void* ext_data, size_t ext_step = 0)
        : rows(rows_),
          cols(cols_),
          channels(channels_),
          dtype(dtype_),
          step(ext_step ? ext_step : static_cast<size_t>(cols_) * channels_ * dataTypeSize(dtype_)),
          data(static_cast<uint8_t*>(ext_data)) {}

    bool empty() const { return data == nullptr || rows <= 0 || cols <= 0; }
    Size size() const { return {cols, rows}; }
    size_t elemSize() const { return static_cast<size_t>(channels) * dataTypeSize(dtype); }

    template <typename T>
    T* ptr(int row = 0) {
        return reinterpret_cast<T*>(data + static_cast<size_t>(row) * step);
    }

    template <typename T>
    const T* ptr(int row = 0) const {
        return reinterpret_cast<const T*>(data + static_cast<size_t>(row) * step);
    }

    template <typename T>
    T& at(int row, int col) {
        return ptr<T>(row)[col];
    }

    template <typename T>
    const T& at(int row, int col) const {
        return ptr<T>(row)[col];
    }

    Mat operator()(const Rect& r) const {
        if (empty() || r.width <= 0 || r.height <= 0) return Mat();
        TBM_CHECK(r.x >= 0 && r.y >= 0 && r.x + r.width <= cols && r.y + r.height <= rows);
        Mat sub;
        sub.rows = r.height;
        sub.cols = r.width;
        sub.channels = channels;
        sub.dtype = dtype;
        sub.step = step;
        sub.storage_ = storage_;
        sub.data = data + static_cast<size_t>(r.y) * step + static_cast<size_t>(r.x) * elemSize();
        return sub;
    }

    void copyTo(Mat& dst) const {
        if (empty()) {
            dst = Mat();
            return;
        }
        if (dst.rows != rows || dst.cols != cols || dst.channels != channels || dst.dtype != dtype ||
            dst.data == nullptr) {
            dst = Mat(rows, cols, dtype, channels);
        }
        const size_t rowBytes = static_cast<size_t>(cols) * elemSize();
        for (int r = 0; r < rows; ++r) {
            std::memcpy(dst.ptr<uint8_t>(r), ptr<uint8_t>(r), rowBytes);
        }
    }

    Mat clone() const {
        Mat out;
        copyTo(out);
        return out;
    }

private:
    std::shared_ptr<std::vector<uint8_t>> storage_;
};

} // namespace tbm
