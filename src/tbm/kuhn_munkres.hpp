// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#pragma once

#include <vector>

#include "tbm_types.hpp"

namespace tbm {

///
/// \brief The KuhnMunkres class
///
/// Solves the assignment problem.
///
class KuhnMunkres {
public:
    KuhnMunkres();

    ///
    /// \brief Solves the assignment problem for given dissimilarity matrix.
    /// \param dissimilarity_matrix F32 dissimilarity matrix.
    /// \return Optimal column index for each row. -1 (as size_t) means no column for row.
    ///
    std::vector<size_t> Solve(const Mat& dissimilarity_matrix);

private:
    static constexpr int8_t kStar = 1;
    static constexpr int8_t kPrime = 2;

    Mat dm_;
    Mat marked_;
    std::vector<Point> points_;

    std::vector<int> is_row_visited_;
    std::vector<int> is_col_visited_;

    int n_;

    void TrySimpleCase();
    bool CheckIfOptimumIsFound();
    Point FindUncoveredMinValPos();
    void UpdateDissimilarityMatrix(float val);
    int FindInRow(int row, int8_t what);
    int FindInCol(int col, int8_t what);
    void Run();
};

} // namespace tbm
