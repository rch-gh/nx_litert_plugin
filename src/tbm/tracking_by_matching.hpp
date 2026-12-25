// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#pragma once

#include <array>
#include <deque>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "kalman_filter.hpp"
#include "tbm_types.hpp"

namespace tbm {

struct TrackedObject {
    Rect rect;           ///< Detected object ROI (zero area if N/A).
    double confidence;   ///< Detection confidence level (-1 if N/A).
    int frame_idx;       ///< Frame index where object was detected (-1 if N/A).
    int object_id;       ///< Unique object identifier (-1 if N/A).
    int class_id;        ///< Class identifier (-1 if N/A).
    uint64_t timestamp;  ///< Timestamp in microseconds/milliseconds.
    std::array<uint8_t, 16> chroma_hist{};
    bool has_chroma = false;
    uint8_t dom_r = 0;
    uint8_t dom_g = 0;
    uint8_t dom_b = 0;
    bool has_dom_color = false;
    bool is_low_conf = false;
    bool is_predicted = false;
    bool has_local_motion = true;
    std::vector<float> reid_embedding;

    TrackedObject()
        : confidence(-1),
          frame_idx(-1),
          object_id(-1),
          class_id(-1),
          timestamp(0) {}

    TrackedObject(const Rect& rect_, float confidence_, int frame_idx_, int object_id_,
                  int class_id_ = -1)
        : rect(rect_),
          confidence(confidence_),
          frame_idx(frame_idx_),
          object_id(object_id_),
          class_id(class_id_),
          timestamp(0) {}
};

using TrackedObjects = std::vector<TrackedObject>;

inline bool operator==(const TrackedObject& first, const TrackedObject& second) {
    return first.rect == second.rect &&
           first.confidence == second.confidence &&
           first.frame_idx == second.frame_idx &&
           first.object_id == second.object_id &&
           first.class_id == second.class_id &&
           first.timestamp == second.timestamp;
}

inline bool operator!=(const TrackedObject& first, const TrackedObject& second) {
    return !(first == second);
}

class IImageDescriptor {
public:
    virtual Size size() const = 0;
    virtual void compute(const Mat& mat, Mat& descr) = 0;
    virtual void compute(const std::vector<Mat>& mats, std::vector<Mat>& descrs) = 0;
    virtual ~IImageDescriptor() = default;
};

class ResizedImageDescriptor : public IImageDescriptor {
public:
    explicit ResizedImageDescriptor(const Size& descr_size)
        : descr_size_(descr_size) {
        TBM_CHECK(descr_size.width > 0);
        TBM_CHECK(descr_size.height > 0);
    }

    Size size() const override { return descr_size_; }

    void compute(const Mat& mat, Mat& descr) override;

    void compute(const std::vector<Mat>& mats, std::vector<Mat>& descrs) override {
        descrs.resize(mats.size());
        for (size_t i = 0; i < mats.size(); i++) {
            compute(mats[i], descrs[i]);
        }
    }

private:
    Size descr_size_;
};

class IDescriptorDistance {
public:
    virtual float compute(const Mat& descr1, const Mat& descr2) = 0;
    virtual std::vector<float> compute(const std::vector<Mat>& descrs1,
                                       const std::vector<Mat>& descrs2) = 0;
    virtual ~IDescriptorDistance() = default;
};

class MatchTemplateDistance : public IDescriptorDistance {
public:
    struct DescriptorStats {
        double sum = 0.0;
        double norm = 0.0; ///< sqrt(sum((x - mean)^2))
        int count = 0;
    };

    MatchTemplateDistance(float scale = -1.0f, float offset = 1.0f)
        : scale_(scale), offset_(offset) {}

    float compute(const Mat& descr1, const Mat& descr2) override;
    std::vector<float> compute(const std::vector<Mat>& descrs1,
                               const std::vector<Mat>& descrs2) override;

    static DescriptorStats computeStats(const Mat& descr);
    float computeWithStats(const Mat& descr1, const DescriptorStats& s1,
                           const Mat& descr2, const DescriptorStats& s2) const;

private:
    float scale_;
    float offset_;
};

struct TrackerParams {
    size_t min_track_duration;
    size_t forget_delay;
    float aff_thr_fast;
    float shape_affinity_w;
    float motion_affinity_w;
    float time_affinity_w;
    float min_det_conf;
    Vec2f bbox_aspect_ratios_range;
    Vec2f bbox_heights_range;
    int predict;
    bool drop_forgotten_tracks;
    int max_num_objects_in_track;

    // ByteTrack + BoT-SORT-lite parameters
    float iou_weight;
    float low_conf_iou_thr;
    float iou_gate_thr;
    size_t max_coast_inferences;
    uint64_t max_coast_duration_us;
    uint64_t forget_delay_us;

    TrackerParams();
};

class Track {
public:
    Track(const TrackedObjects& objs, const Mat& descriptor_fast_)
        : objects(objs),
          predicted_rect(!objs.empty() ? objs.back().rect : Rect()),
          descriptor_fast(descriptor_fast_),
          ema_chroma_hist(!objs.empty() ? objs.back().chroma_hist : std::array<uint8_t, 16>{}),
          has_ema_chroma(!objs.empty() && objs.back().has_chroma),
          reid_embedding(!objs.empty() ? objs.back().reid_embedding : std::vector<float>{}),
          lost(0),
          missed_inferences(0),
          last_seen_timestamp(!objs.empty() ? objs.back().timestamp : 0),
          ema_conf(!objs.empty() && objs.back().confidence >= 0.0 ? objs.back().confidence : 0.0),
          has_ema_conf(!objs.empty() && objs.back().confidence >= 0.0),
          length(1) {
        TBM_CHECK(!objs.empty());
        first_object = objs[0];
        kf.init(objs.back().rect);
    }

    bool empty() const { return objects.empty(); }
    size_t size() const { return objects.size(); }
    const TrackedObject& operator[](size_t i) const { return objects[i]; }
    TrackedObject& operator[](size_t i) { return objects[i]; }
    const TrackedObject& back() const {
        TBM_CHECK(!empty());
        return objects.back();
    }
    TrackedObject& back() {
        TBM_CHECK(!empty());
        return objects.back();
    }

    TrackedObjects objects;
    Rect predicted_rect;
    Mat descriptor_fast;
    MatchTemplateDistance::DescriptorStats descriptor_stats;
    bool has_descriptor_stats = false;
    std::array<uint8_t, 16> ema_chroma_hist{};
    bool has_ema_chroma = false;
    std::vector<float> reid_embedding;
    KalmanBoxFilter kf;
    size_t lost;
    size_t missed_inferences;
    uint64_t last_seen_timestamp;
    double ema_conf;
    bool has_ema_conf;
    // OC-SORT observation history (last real, non-predicted observation prior to objects.back()).
    Rect prev_obs_rect;
    uint64_t prev_obs_timestamp = 0;
    bool has_prev_obs = false;
    TrackedObject first_object;
    size_t length;
};

class ITrackerByMatching {
public:
    using Descriptor = std::shared_ptr<IImageDescriptor>;
    using Distance = std::shared_ptr<IDescriptorDistance>;

    virtual ~ITrackerByMatching() = default;

    virtual void process(const Mat& frame, const TrackedObjects& detections,
                         uint64_t timestamp, bool has_detections = true) = 0;

    virtual const TrackerParams& params() const = 0;
    virtual void setParams(const TrackerParams& params) = 0;

    virtual const Descriptor& descriptorFast() const = 0;
    virtual void setDescriptorFast(const Descriptor& val) = 0;

    virtual const Distance& distanceFast() const = 0;
    virtual void setDistanceFast(const Distance& val) = 0;

    virtual TrackedObjects trackedDetections() const = 0;
    virtual bool isTrackForgotten(size_t id) const = 0;
    virtual const std::unordered_map<size_t, Track>& tracks() const = 0;
    virtual bool isTrackValid(size_t track_id) const = 0;
    virtual void dropForgottenTracks() = 0;
    virtual void advanceLostTracks(size_t missed_frames) = 0;
};

std::shared_ptr<ITrackerByMatching> createTrackerByMatching(
    const TrackerParams& params = TrackerParams());

} // namespace tbm
