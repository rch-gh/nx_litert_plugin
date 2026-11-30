// Copyright 2019-present Network Optix, Inc. Licensed under MPL 2.0: www.mozilla.org/MPL/2.0/

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <tbm/tbm_types.hpp>

#include <nx/kit/json.h>
#include <nx/sdk/analytics/rect.h>

#include "settings.h"

namespace nx::vms_server_plugins::analytics::nx_litert_plugin {

enum class Direction
{
    none,
    left,
    right,
    absent,
};

struct Point
{
    float m_x = 0.0F;
    float m_y = 0.0F;

    Point() = default;
    Point(float x, float y) : m_x(x), m_y(y) {}

    float x() const { return m_x; }
    float y() const { return m_y; }
};

struct Line
{
    Point first;
    Point second;
};

struct Rect
{
    Point m_min;
    Point m_max;

    Rect() = default;
    Rect(Point minCorner, Point maxCorner) : m_min(minCorner), m_max(maxCorner) {}

    const Point& min_corner() const { return m_min; }
    const Point& max_corner() const { return m_max; }
};

using Polyline = std::vector<Point>;

struct Polygon
{
    std::vector<Point> vertices;

    bool empty() const { return vertices.empty(); }
};

namespace detail {

inline double cross2d(Point a, Point b, Point c) noexcept
{
    return static_cast<double>(b.x() - a.x()) * static_cast<double>(c.y() - a.y())
        - static_cast<double>(b.y() - a.y()) * static_cast<double>(c.x() - a.x());
}

inline bool onSegment(Point p, Point q, Point r) noexcept
{
    return q.x() <= std::max(p.x(), r.x()) && q.x() >= std::min(p.x(), r.x())
        && q.y() <= std::max(p.y(), r.y()) && q.y() >= std::min(p.y(), r.y());
}

inline float polygonSignedArea(const std::vector<Point>& pts) noexcept
{
    if (pts.size() < 3)
        return 0.0F;
    double area2 = 0.0;
    for (size_t i = 0; i < pts.size(); ++i)
    {
        const Point& p0 = pts[i];
        const Point& p1 = pts[(i + 1) % pts.size()];
        area2 += static_cast<double>(p0.x()) * p1.y() - static_cast<double>(p1.x()) * p0.y();
    }
    return static_cast<float>(area2 * 0.5);
}

template <typename InsideFn, typename IntersectFn>
inline std::vector<Point> clipPolygonEdge(
    const std::vector<Point>& poly,
    InsideFn isInside,
    IntersectFn intersect)
{
    if (poly.empty())
        return {};
    std::vector<Point> out;
    out.reserve(poly.size() + 2);
    Point prev = poly.back();
    bool prevInside = isInside(prev);
    for (const Point& curr : poly)
    {
        const bool currInside = isInside(curr);
        if (currInside)
        {
            if (!prevInside)
                out.push_back(intersect(prev, curr));
            out.push_back(curr);
        }
        else if (prevInside)
        {
            out.push_back(intersect(prev, curr));
        }
        prev = curr;
        prevInside = currInside;
    }
    return out;
}

} // namespace detail

inline Point returnCentroid(const Rect& rect) noexcept
{
    return Point(
        0.5F * (rect.min_corner().x() + rect.max_corner().x()),
        0.5F * (rect.min_corner().y() + rect.max_corner().y()));
}

inline Point returnCentroid(const Polygon& poly) noexcept
{
    const auto& pts = poly.vertices;
    if (pts.empty())
        return {};
    if (pts.size() < 3)
    {
        float sx = 0.0F, sy = 0.0F;
        for (const auto& p : pts)
        {
            sx += p.x();
            sy += p.y();
        }
        return Point(sx / pts.size(), sy / pts.size());
    }

    double area2 = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    for (size_t i = 0; i < pts.size(); ++i)
    {
        const Point& p0 = pts[i];
        const Point& p1 = pts[(i + 1) % pts.size()];
        const double cross = static_cast<double>(p0.x()) * p1.y() - static_cast<double>(p1.x()) * p0.y();
        area2 += cross;
        cx += (static_cast<double>(p0.x()) + p1.x()) * cross;
        cy += (static_cast<double>(p0.y()) + p1.y()) * cross;
    }
    if (std::fabs(area2) < 1e-12)
        return pts.front();
    return Point(static_cast<float>(cx / (3.0 * area2)), static_cast<float>(cy / (3.0 * area2)));
}

inline bool within(Point p, const Rect& rect) noexcept
{
    return p.x() >= rect.min_corner().x() && p.x() <= rect.max_corner().x()
        && p.y() >= rect.min_corner().y() && p.y() <= rect.max_corner().y();
}

inline bool within(Point p, const Polygon& poly) noexcept
{
    const auto& pts = poly.vertices;
    if (pts.size() < 3)
        return false;
    bool inside = false;
    for (size_t i = 0, j = pts.size() - 1; i < pts.size(); j = i++)
    {
        const float xi = pts[i].x(), yi = pts[i].y();
        const float xj = pts[j].x(), yj = pts[j].y();
        const bool intersect = ((yi > p.y()) != (yj > p.y()))
            && (p.x() < (xj - xi) * (p.y() - yi) / (yj - yi) + xi);
        if (intersect)
            inside = !inside;
    }
    return inside;
}

inline bool intersects(Line a, Line b) noexcept
{
    const double d1 = detail::cross2d(b.first, b.second, a.first);
    const double d2 = detail::cross2d(b.first, b.second, a.second);
    const double d3 = detail::cross2d(a.first, a.second, b.first);
    const double d4 = detail::cross2d(a.first, a.second, b.second);

    if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
        ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0)))
    {
        return true;
    }
    if (d1 == 0.0 && detail::onSegment(b.first, a.first, b.second)) return true;
    if (d2 == 0.0 && detail::onSegment(b.first, a.second, b.second)) return true;
    if (d3 == 0.0 && detail::onSegment(a.first, b.first, a.second)) return true;
    if (d4 == 0.0 && detail::onSegment(a.first, b.second, a.second)) return true;
    return false;
}

inline bool intersects(const Rect& rect, const Polyline& polyline) noexcept
{
    if (polyline.empty())
        return false;
    if (polyline.size() == 1)
        return within(polyline[0], rect);

    const Point tl(rect.min_corner().x(), rect.min_corner().y());
    const Point tr(rect.max_corner().x(), rect.min_corner().y());
    const Point br(rect.max_corner().x(), rect.max_corner().y());
    const Point bl(rect.min_corner().x(), rect.max_corner().y());
    const Line edges[4] = {{tl, tr}, {tr, br}, {br, bl}, {bl, tl}};

    for (size_t i = 0; i + 1 < polyline.size(); ++i)
    {
        const Line seg{polyline[i], polyline[i + 1]};
        if (within(seg.first, rect) || within(seg.second, rect))
            return true;
        for (const Line& edge : edges)
        {
            if (intersects(seg, edge))
                return true;
        }
    }
    return false;
}

class RoiLine
{
public:
    static constexpr int kMaxCount = 3;
    static constexpr int kMaxPoints = 20;

    Polyline value;
    Direction direction = Direction::none;
    int index = 0;
    std::string name;
};

using namespace std::chrono_literals;

class RoiArea
{
public:
    static constexpr int kMaxCount = 3;
    static constexpr int kMaxPoints = 30;

public:
    inline Point getCentroid() const
    {
        if (!m_centroid)
            m_centroid = returnCentroid(value);
        return *m_centroid;
    }

public:
    Polygon value;
    int index = 0;
    std::string name;

    bool entranceDetectionEnabled =
        settings::roi_area::entrance_detection_enabled::kDefault;

    bool exitDetectionEnabled =
        settings::roi_area::exit_detection_enabled::kDefault;

    bool appearanceDetectionEnabled =
        settings::roi_area::appearance_detection_enabled::kDefault;

    bool disappearanceDetectionEnabled =
        settings::roi_area::disappearance_detection_enabled::kDefault;

    bool loiteringDetectionEnabled =
        settings::roi_area::loitering_detection_enabled::kDefault;

    bool crossingEnabled =
        settings::roi_area::crossing_enabled::kDefault;

    float detectionSensitivity =
        settings::roi_area::detection_sensitivity::kDefault;

    std::chrono::seconds loiteringDetectionDuration =
        settings::roi_area::loitering_detection_duration::kDefault;

private:
    mutable std::optional<Point> m_centroid;
};

using RoiLinePtr = std::shared_ptr<RoiLine>;
using RoiAreaPtr = std::shared_ptr<RoiArea>;
using RoiAreaConstPtr = std::shared_ptr<const RoiArea>;

using PointList = std::vector<Point>;
using RoiLineList = std::vector<RoiLinePtr>;
using RoiAreaList = std::vector<RoiAreaPtr>;

inline Direction intersectionDirection(Line line0, Line line1) noexcept
{
    const float line0x = line0.second.x() - line0.first.x();
    const float line0y = line0.second.y() - line0.first.y();
    const float line1x = line1.second.x() - line1.first.x();
    const float line1y = line1.second.y() - line1.first.y();
    return (line0x * line1y - line0y * line1x > 0) ? Direction::left : Direction::right;
}

inline Direction intersectionDirection(const Polyline& polyline, Line line) noexcept
{
    if (polyline.size() < 2)
        return Direction::none;

    Direction result = Direction::none;
    for (size_t i = 0; i + 1 < polyline.size(); ++i)
    {
        const Line polylineSegment = {polyline[i], polyline[i + 1]};
        if (intersects(line, polylineSegment))
        {
            const Direction direction = intersectionDirection(line, polylineSegment);
            if (result == Direction::none)
                result = direction;
            else if (direction != result)
                result = Direction::absent;
        }
    }
    return result;
}

inline Point lineDirection(Line line)
{
    return Point(line.second.x() - line.first.x(), line.second.y() - line.first.y());
}

inline Point lineOrthogonalDirection(Line line)
{
    Point direction = lineDirection(line);
    return Point(-direction.y(), direction.x());
}

inline Line linePerpendicular(Line line, Point point)
{
    Point orthogonalDirection = lineOrthogonalDirection(line);
    Point secondPoint = Point(
        point.x() + orthogonalDirection.x(),
        point.y() + orthogonalDirection.y());
    return Line{point, secondPoint};
}

inline std::optional<Point> lineSegmentIntersectionPoint(Line line, Line segment)
{
    const double x1 = line.first.x();
    const double x2 = line.second.x();
    const double y1 = line.first.y();
    const double y2 = line.second.y();
    const double x3 = segment.first.x();
    const double x4 = segment.second.x();
    const double y3 = segment.first.y();
    const double y4 = segment.second.y();
    const double denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4);
    if (std::fabs(denominator) < 1e-12)
        return std::nullopt;

    const double x = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denominator;
    const double y = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denominator;
    const Point linesIntersection(static_cast<float>(x), static_cast<float>(y));
    const Rect envelope(
        Point(std::min(segment.first.x(), segment.second.x()),
              std::min(segment.first.y(), segment.second.y())),
        Point(std::max(segment.first.x(), segment.second.x()),
              std::max(segment.first.y(), segment.second.y())));
    if (within(linesIntersection, envelope))
        return linesIntersection;
    return std::nullopt;
}

inline float rectFractionInsidePolygon(Rect rect, const Polygon& polygon)
{
    const float rectW = rect.max_corner().x() - rect.min_corner().x();
    const float rectH = rect.max_corner().y() - rect.min_corner().y();
    const float rectArea = rectW * rectH;
    if (rectArea <= 0.0F || polygon.vertices.size() < 3)
        return 0.0F;

    const float xMin = rect.min_corner().x();
    const float yMin = rect.min_corner().y();
    const float xMax = rect.max_corner().x();
    const float yMax = rect.max_corner().y();

    std::vector<Point> clipped = polygon.vertices;
    // Sutherland-Hodgman against the 4 half-planes of the axis-aligned rect.
    clipped = detail::clipPolygonEdge(clipped,
        [xMin](Point p) { return p.x() >= xMin; },
        [xMin](Point a, Point b) {
            const float t = (xMin - a.x()) / (b.x() - a.x());
            return Point(xMin, a.y() + t * (b.y() - a.y()));
        });
    clipped = detail::clipPolygonEdge(clipped,
        [xMax](Point p) { return p.x() <= xMax; },
        [xMax](Point a, Point b) {
            const float t = (xMax - a.x()) / (b.x() - a.x());
            return Point(xMax, a.y() + t * (b.y() - a.y()));
        });
    clipped = detail::clipPolygonEdge(clipped,
        [yMin](Point p) { return p.y() >= yMin; },
        [yMin](Point a, Point b) {
            const float t = (yMin - a.y()) / (b.y() - a.y());
            return Point(a.x() + t * (b.x() - a.x()), yMin);
        });
    clipped = detail::clipPolygonEdge(clipped,
        [yMax](Point p) { return p.y() <= yMax; },
        [yMax](Point a, Point b) {
            const float t = (yMax - a.y()) / (b.y() - a.y());
            return Point(a.x() + t * (b.x() - a.x()), yMax);
        });

    if (clipped.size() < 3)
        return 0.0F;

    return std::fabs(detail::polygonSignedArea(clipped)) / rectArea;
}

inline tbm::Rect convertRectToTbmRect(Rect rect, int width, int height)
{
    return tbm::Rect(
        /*x*/ (int) (rect.min_corner().x() * width),
        /*y*/ (int) (rect.min_corner().y() * height),
        /*width*/ (int) ((rect.max_corner().x() - rect.min_corner().x()) * width),
        /*height*/ (int) ((rect.max_corner().y() - rect.min_corner().y()) * height)) &
        tbm::Rect(/*x*/ 0, /*y*/ 0, /*width*/ width, /*height*/ height);
}

inline nx::sdk::analytics::Rect convertRectToNxRect(Rect rect)
{
    return {
        /*x*/ rect.min_corner().x(),
        /*y*/ rect.min_corner().y(),
        /*width*/ rect.max_corner().x() - rect.min_corner().x(),
        /*height*/ rect.max_corner().y() - rect.min_corner().y(),
    };
}

inline Rect convertTbmRectToRect(tbm::Rect rect, int width, int height)
{
    if (width <= 0 || height <= 0)
        return {};
    float xMin = (float) rect.x / width;
    float yMin = (float) rect.y / height;
    float xMax = xMin + (float) rect.width / width;
    float yMax = yMin + (float) rect.height / height;
    return {
        /*min_corner*/ { xMin, yMin },
        /*max_corner*/ { xMax, yMax },
    };
}

inline bool isDegeneratePoints(const std::vector<Point>& points)
{
    if (points.size() < 2)
        return true;

    float minX = points[0].x();
    float maxX = points[0].x();
    float minY = points[0].y();
    float maxY = points[0].y();
    for (size_t i = 1; i < points.size(); ++i)
    {
        minX = std::min(minX, points[i].x());
        maxX = std::max(maxX, points[i].x());
        minY = std::min(minY, points[i].y());
        maxY = std::max(maxY, points[i].y());
    }
    return (maxX - minX) <= 1e-6F && (maxY - minY) <= 1e-6F;
}

inline RoiLinePtr convertJsonStringToRoiLinePtr(const std::string& jsonString)
{
    std::string parsingError;
    const auto json = nx::kit::Json::parse(jsonString, parsingError);
    const auto figureJson = json["figure"];
    const auto pointsJson = figureJson["points"];
    auto result = std::make_shared<RoiLine>();
    for (const auto& pointJsonArray: pointsJson.array_items())
    {
        const auto x = (float) pointJsonArray[0].number_value();
        const auto y = (float) pointJsonArray[1].number_value();
        result->value.emplace_back(x, y);
    }
    if (isDegeneratePoints(result->value))
        return nullptr;

    result->name = json["label"].string_value();
    const std::string direction = figureJson["direction"].string_value();
    if (direction == "left")
        result->direction = Direction::left;
    else if (direction == "right")
        result->direction = Direction::right;
    else
        result->direction = Direction::absent;
    return result;
}

inline RoiAreaPtr convertJsonStringToRoiAreaPtr(const std::string& jsonString)
{
    std::string parsingError;
    const auto json = nx::kit::Json::parse(jsonString, parsingError);
    const auto figureJson = json["figure"];
    const auto pointsJson = figureJson["points"];
    auto result = std::make_shared<RoiArea>();
    for (const auto& pointJsonArray: pointsJson.array_items())
    {
        const auto x = (float) pointJsonArray[0].number_value();
        const auto y = (float) pointJsonArray[1].number_value();
        result->value.vertices.emplace_back(x, y);
    }
    if (result->value.vertices.size() < 3 || isDegeneratePoints(result->value.vertices))
        return nullptr;

    result->name = json["label"].string_value();
    return result;
}

} // namespace nx::vms_server_plugins::analytics::nx_litert_plugin
