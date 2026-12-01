// litelt/config.h
#pragma once
#include <Eigen/Dense>

namespace litelt {

template <typename S> using MatS = Eigen::Matrix<S, -1, -1>;
template <typename S> using RowS = Eigen::Matrix<S, 1, -1>;
template <typename S> using ColS = Eigen::Matrix<S, -1, 1>;

using Tensor  = Eigen::MatrixXf;
using DTensor = Eigen::MatrixXd;
using IVec    = Eigen::Matrix<int, -1, 1>;

}
