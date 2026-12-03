#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "itkCompositeTransform.h"
#include "itkDisplacementFieldTransform.h"
#include "itkImage.h"
#include "itkImageFileReader.h"
#include "itkImageFileWriter.h"
#include "itkMatrixOffsetTransformBase.h"
#include "itkMultiThreaderBase.h"
#include "itkPoint.h"
#include "itkTransform.h"
#include "itkTransformFileReader.h"
#include "itkTransformFileWriter.h"
#include "itkTranslationTransform.h"
#include "itkVector.h"

#include "vnl/algo/vnl_matrix_inverse.h"
#include "vnl/algo/vnl_svd.h"
#include "vnl/vnl_matrix.h"
#include "vnl/vnl_matrix_fixed.h"
#include "vnl/vnl_vector_fixed.h"

namespace {

constexpr unsigned int kDim = 3;

using Point3D = itk::Point<double, kDim>;
using Vector3D = itk::Vector<double, kDim>;
using Vector3F = itk::Vector<float, kDim>;
using FieldDoubleType = itk::Image<Vector3D, kDim>;
using FieldFloatType = itk::Image<Vector3F, kDim>;
using TransformDoubleBase = itk::Transform<double, kDim, kDim>;
using CompositeDoubleType = itk::CompositeTransform<double, kDim>;
using DispTransformDoubleType = itk::DisplacementFieldTransform<double, kDim>;
using DispTransformFloatType = itk::DisplacementFieldTransform<float, kDim>;

struct Options {
  std::string inputPath;
  std::string referencePath;
  std::string outputPath;
  bool useDouble = false;
  double tolerance = 1e-3;
  int maxIter = 500;
  int numThreads = 0;
  bool verbose = false;
};

std::string ToLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

bool EndsWith(const std::string &str, const std::string &suffix) {
  if (suffix.size() > str.size()) {
    return false;
  }
  return std::equal(suffix.rbegin(), suffix.rend(), str.rbegin());
}

bool IsNiftiPath(const std::string &path) {
  const std::string lower = ToLower(path);
  return EndsWith(lower, ".nii") || EndsWith(lower, ".nii.gz");
}

void PrintUsage(const char *progName) {
  std::cout
      << "Usage: " << progName << " -i <input_transform> -r <reference_volume> -o <output_transform> [options]\n\n"
      << "Invert an ITK transform (.nii, .nii.gz, .h5, .tfm, .mat) onto a reference volume grid.\n\n"
      << "Required arguments:\n"
      << "  -i, --input <path>       Input forward transform (.nii.gz, .nii, .h5, .tfm, .mat)\n"
      << "  -r, --reference <path>   Reference volume defining the output grid\n"
      << "  -o, --output <path>      Output inverse displacement field (.nii.gz, .nii, .h5)\n\n"
      << "Optional arguments:\n"
      << "  --float                  Write float32 output (default)\n"
      << "  --double                 Write float64 output\n"
      << "  --tolerance <mm>         Convergence tolerance in mm (default: 1e-3)\n"
      << "  --max-iter <n>           Maximum iterations per voxel (default: 500)\n"
      << "  --threads <n>            Number of worker threads (default: 0 = auto)\n"
      << "  -v, --verbose            Print detailed timing and convergence statistics\n"
      << "  -h, --help               Show this help message\n";
}

bool ParseArgs(int argc, char *argv[], Options &opts) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto needValue = [&](const std::string &flag) -> const char * {
      if (i + 1 >= argc) {
        std::cerr << "Error: Missing value for " << flag << "\n";
        return nullptr;
      }
      return argv[++i];
    };

    if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      std::exit(0);
    } else if (arg == "-i" || arg == "--input") {
      const char *val = needValue(arg);
      if (!val) return false;
      opts.inputPath = val;
    } else if (arg == "-r" || arg == "--reference") {
      const char *val = needValue(arg);
      if (!val) return false;
      opts.referencePath = val;
    } else if (arg == "-o" || arg == "--output") {
      const char *val = needValue(arg);
      if (!val) return false;
      opts.outputPath = val;
    } else if (arg == "--float") {
      opts.useDouble = false;
    } else if (arg == "--double") {
      opts.useDouble = true;
    } else if (arg == "--tolerance") {
      const char *val = needValue(arg);
      if (!val) return false;
      opts.tolerance = std::stod(val);
    } else if (arg == "--max-iter") {
      const char *val = needValue(arg);
      if (!val) return false;
      opts.maxIter = std::stoi(val);
    } else if (arg == "--threads") {
      const char *val = needValue(arg);
      if (!val) return false;
      opts.numThreads = std::stoi(val);
    } else if (arg == "-v" || arg == "--verbose") {
      opts.verbose = true;
    } else {
      std::cerr << "Error: Unknown argument: " << arg << "\n";
      return false;
    }
  }

  if (opts.inputPath.empty() || opts.referencePath.empty() || opts.outputPath.empty()) {
    std::cerr << "Error: -i/--input, -r/--reference, and -o/--output are required.\n";
    return false;
  }
  if (!(opts.tolerance > 0.0) || !std::isfinite(opts.tolerance)) {
    std::cerr << "Error: --tolerance must be a positive finite number.\n";
    return false;
  }
  if (opts.maxIter <= 0) {
    std::cerr << "Error: --max-iter must be positive.\n";
    return false;
  }
  return true;
}

// Fast, lock-free trilinear interpolation on an ITK 3D displacement field.
inline bool SampleDisplacementClamped(const FieldDoubleType *field,
                                      const Vector3D *buffer,
                                      const itk::Size<kDim> &size,
                                      const itk::ContinuousIndex<double, kDim> &cidx,
                                      Vector3D &outDisp,
                                      bool &inBounds) {
  const double maxX = static_cast<double>(size[0] > 0 ? size[0] - 1 : 0);
  const double maxY = static_cast<double>(size[1] > 0 ? size[1] - 1 : 0);
  const double maxZ = static_cast<double>(size[2] > 0 ? size[2] - 1 : 0);

  const double cx = cidx[0];
  const double cy = cidx[1];
  const double cz = cidx[2];

  inBounds = (cx >= -1e-6 && cx <= maxX + 1e-6 &&
              cy >= -1e-6 && cy <= maxY + 1e-6 &&
              cz >= -1e-6 && cz <= maxZ + 1e-6);

  const double x = std::clamp(cx, 0.0, maxX);
  const double y = std::clamp(cy, 0.0, maxY);
  const double z = std::clamp(cz, 0.0, maxZ);

  const std::size_t nx = size[0];
  const std::size_t ny = size[1];
  const std::size_t nz = size[2];

  const std::size_t x0 = static_cast<std::size_t>(std::floor(x));
  const std::size_t y0 = static_cast<std::size_t>(std::floor(y));
  const std::size_t z0 = static_cast<std::size_t>(std::floor(z));

  const std::size_t x1 = std::min(x0 + 1, nx - 1);
  const std::size_t y1 = std::min(y0 + 1, ny - 1);
  const std::size_t z1 = std::min(z0 + 1, nz - 1);

  const double fx = x - static_cast<double>(x0);
  const double fy = y - static_cast<double>(y0);
  const double fz = z - static_cast<double>(z0);

  const double wx0 = 1.0 - fx;
  const double wy0 = 1.0 - fy;
  const double wz0 = 1.0 - fz;

  const std::size_t strideY = nx;
  const std::size_t strideZ = nx * ny;

  const std::size_t o000 = x0 + strideY * y0 + strideZ * z0;
  const std::size_t o100 = x1 + strideY * y0 + strideZ * z0;
  const std::size_t o010 = x0 + strideY * y1 + strideZ * z0;
  const std::size_t o110 = x1 + strideY * y1 + strideZ * z0;
  const std::size_t o001 = x0 + strideY * y0 + strideZ * z1;
  const std::size_t o101 = x1 + strideY * y0 + strideZ * z1;
  const std::size_t o011 = x0 + strideY * y1 + strideZ * z1;
  const std::size_t o111 = x1 + strideY * y1 + strideZ * z1;

  const double w000 = wx0 * wy0 * wz0;
  const double w100 = fx  * wy0 * wz0;
  const double w010 = wx0 * fy  * wz0;
  const double w110 = fx  * fy  * wz0;
  const double w001 = wx0 * wy0 * fz;
  const double w101 = fx  * wy0 * fz;
  const double w011 = wx0 * fy  * fz;
  const double w111 = fx  * fy  * fz;

  (void)field;
  for (unsigned int d = 0; d < kDim; ++d) {
    const double v = w000 * buffer[o000][d] + w100 * buffer[o100][d] +
                     w010 * buffer[o010][d] + w110 * buffer[o110][d] +
                     w001 * buffer[o001][d] + w101 * buffer[o101][d] +
                     w011 * buffer[o011][d] + w111 * buffer[o111][d];
    if (!std::isfinite(v)) {
      return false;
    }
    outDisp[d] = v;
  }
  return true;
}

// Solve 3x3 linear system A * x = b using Cramer's rule / Gaussian elimination with partial pivoting.
inline bool Solve3x3(const vnl_matrix_fixed<double, 3, 3> &A,
                     const vnl_vector_fixed<double, 3> &b,
                     vnl_vector_fixed<double, 3> &x) {
  double m[3][4] = {
      {A(0, 0), A(0, 1), A(0, 2), b[0]},
      {A(1, 0), A(1, 1), A(1, 2), b[1]},
      {A(2, 0), A(2, 1), A(2, 2), b[2]},
  };

  for (int col = 0; col < 3; ++col) {
    int pivot = col;
    double maxAbs = std::abs(m[col][col]);
    for (int row = col + 1; row < 3; ++row) {
      const double v = std::abs(m[row][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivot = row;
      }
    }
    if (maxAbs < 1e-12 || !std::isfinite(maxAbs)) {
      return false;
    }
    if (pivot != col) {
      for (int k = col; k < 4; ++k) {
        std::swap(m[col][k], m[pivot][k]);
      }
    }
    const double diag = m[col][col];
    for (int row = col + 1; row < 3; ++row) {
      const double factor = m[row][col] / diag;
      for (int k = col + 1; k < 4; ++k) {
        m[row][k] -= factor * m[col][k];
      }
    }
  }

  for (int row = 2; row >= 0; --row) {
    double sum = m[row][3];
    for (int col = row + 1; col < 3; ++col) {
      sum -= m[row][col] * x[col];
    }
    x[row] = sum / m[row][row];
    if (!std::isfinite(x[row])) {
      return false;
    }
  }
  return true;
}

class InverseLayer {
 public:
  virtual ~InverseLayer() = default;
  // Given target point x, compute y = T^{-1}(x).
  // Returns true if solved within tolerance (or analytically), false if fallback was used.
  virtual bool InvertPoint(const Point3D &x,
                           Point3D &y,
                           double tolerance,
                           int maxIter) const = 0;
  virtual std::string Description() const = 0;
};

class AnalyticInverseLayer final : public InverseLayer {
 public:
  AnalyticInverseLayer(TransformDoubleBase::ConstPointer invTransform, std::string desc)
      : m_InvTransform(std::move(invTransform)), m_Desc(std::move(desc)) {}

  bool InvertPoint(const Point3D &x, Point3D &y, double, int) const override {
    y = m_InvTransform->TransformPoint(x);
    return true;
  }

  std::string Description() const override { return m_Desc; }

 private:
  TransformDoubleBase::ConstPointer m_InvTransform;
  std::string m_Desc;
};

class DisplacementFieldInverseLayer final : public InverseLayer {
 public:
  explicit DisplacementFieldInverseLayer(FieldDoubleType::ConstPointer field)
      : m_Field(std::move(field)),
        m_Buffer(m_Field->GetBufferPointer()),
        m_Size(m_Field->GetLargestPossibleRegion().GetSize()) {
    const auto spacing = m_Field->GetSpacing();
    m_MinSpacing = std::min({spacing[0], spacing[1], spacing[2]});
    m_MaxSpacing = std::max({spacing[0], spacing[1], spacing[2]});
    m_FdStep = std::max(0.5 * m_MinSpacing, 1e-4);
    m_MaxStep = std::max(50.0 * m_MaxSpacing, 50.0);

    FitGlobalAffine();
  }

  bool InvertPoint(const Point3D &x,
                   Point3D &yOut,
                   double tolerance,
                   int maxIter) const override {
    const double tolSq = tolerance * tolerance;

    // 1. Initial guess from global inverse affine
    const Point3D yAff = ApplyAffineInv(x);

    auto evalPoint = [&](const Point3D &pt, Vector3D &residual, double &errSq, bool &inBounds) -> bool {
      itk::ContinuousIndex<double, kDim> cidx;
      (void)m_Field->TransformPhysicalPointToContinuousIndex(pt, cidx);
      Vector3D disp;
      if (!SampleDisplacementClamped(m_Field.GetPointer(), m_Buffer, m_Size, cidx, disp, inBounds)) {
        return false;
      }
      for (unsigned int d = 0; d < kDim; ++d) {
        residual[d] = x[d] - (pt[d] + disp[d]);
      }
      errSq = residual.GetSquaredNorm();
      return std::isfinite(errSq);
    };

    auto clampToDomain = [&](const Point3D &pt) -> Point3D {
      itk::ContinuousIndex<double, kDim> cidx;
      (void)m_Field->TransformPhysicalPointToContinuousIndex(pt, cidx);
      for (unsigned int d = 0; d < kDim; ++d) {
        const double hi = static_cast<double>(m_Size[d] > 0 ? m_Size[d] - 1 : 0);
        cidx[d] = std::clamp(cidx[d], 0.0, hi);
      }
      Point3D clamped;
      m_Field->TransformContinuousIndexToPhysicalPoint(cidx, clamped);
      return clamped;
    };

    Point3D y = yAff;
    Vector3D r;
    double errSq = std::numeric_limits<double>::infinity();
    bool inBounds = false;

    if (!evalPoint(y, r, errSq, inBounds)) {
      yOut = yAff;
      return false;
    }

    if (!inBounds) {
      // Compare clamped affine point and identity point (if inside domain)
      Point3D yClamped = clampToDomain(yAff);
      Vector3D rC;
      double errC = std::numeric_limits<double>::infinity();
      bool inC = false;
      if (evalPoint(yClamped, rC, errC, inC) && errC < errSq) {
        y = yClamped;
        r = rC;
        errSq = errC;
        inBounds = inC;
      }

      Vector3D rId;
      double errId = std::numeric_limits<double>::infinity();
      bool inId = false;
      if (evalPoint(x, rId, errId, inId) && inId && errId < errSq) {
        y = x;
        r = rId;
        errSq = errId;
        inBounds = inId;
      }
    }

    Point3D bestY = y;
    double bestErrSq = errSq;
    bool bestInBounds = inBounds;

    if (bestErrSq <= tolSq && bestInBounds) {
      yOut = bestY;
      return true;
    }

    double lambda = 1e-6;
    const double h = m_FdStep;

    for (int iter = 0; iter < maxIter; ++iter) {
      if (errSq <= tolSq && inBounds) {
        yOut = y;
        return true;
      }

      // Compute 3x3 Jacobian J = I + du/dy via central/one-sided finite differences
      vnl_matrix_fixed<double, 3, 3> J;
      J.set_identity();

      for (unsigned int col = 0; col < kDim; ++col) {
        Point3D yPlus = y;
        Point3D yMinus = y;
        yPlus[col] += h;
        yMinus[col] -= h;

        itk::ContinuousIndex<double, kDim> cPlus, cMinus;
        (void)m_Field->TransformPhysicalPointToContinuousIndex(yPlus, cPlus);
        (void)m_Field->TransformPhysicalPointToContinuousIndex(yMinus, cMinus);

        Vector3D uPlus, uMinus;
        bool inPlus = false, inMinus = false;
        const bool okPlus = SampleDisplacementClamped(m_Field.GetPointer(), m_Buffer, m_Size, cPlus, uPlus, inPlus);
        const bool okMinus = SampleDisplacementClamped(m_Field.GetPointer(), m_Buffer, m_Size, cMinus, uMinus, inMinus);

        if (okPlus && okMinus && inPlus && inMinus) {
          const double inv2h = 0.5 / h;
          for (unsigned int row = 0; row < kDim; ++row) {
            J(row, col) += (uPlus[row] - uMinus[row]) * inv2h;
          }
        } else {
          // One-sided fallback using current displacement u(y) = x - y - r
          Vector3D uCurr;
          for (unsigned int d = 0; d < kDim; ++d) {
            uCurr[d] = x[d] - y[d] - r[d];
          }
          if (okPlus && inPlus) {
            const double invh = 1.0 / h;
            for (unsigned int row = 0; row < kDim; ++row) {
              J(row, col) += (uPlus[row] - uCurr[row]) * invh;
            }
          } else if (okMinus && inMinus) {
            const double invh = 1.0 / h;
            for (unsigned int row = 0; row < kDim; ++row) {
              J(row, col) += (uCurr[row] - uMinus[row]) * invh;
            }
          }
        }
      }

      vnl_vector_fixed<double, 3> rhs(r[0], r[1], r[2]);
      vnl_vector_fixed<double, 3> delta;
      bool solved = false;

      if (lambda <= 1e-5) {
        solved = Solve3x3(J, rhs, delta);
      }
      if (!solved) {
        vnl_matrix_fixed<double, 3, 3> JT = J.transpose();
        vnl_matrix_fixed<double, 3, 3> H = JT * J;
        for (unsigned int d = 0; d < kDim; ++d) {
          H(d, d) += lambda;
        }
        vnl_vector_fixed<double, 3> g = JT * rhs;
        solved = Solve3x3(H, g, delta);
      }

      if (!solved) {
        lambda *= 10.0;
        if (lambda > 1e8) {
          break;
        }
        continue;
      }

      const double stepNorm = delta.two_norm();
      if (stepNorm > m_MaxStep) {
        delta *= (m_MaxStep / stepNorm);
      }

      bool accepted = false;
      double alpha = 1.0;
      for (int ls = 0; ls < 5; ++ls) {
        Point3D yCand;
        for (unsigned int d = 0; d < kDim; ++d) {
          yCand[d] = y[d] + alpha * delta[d];
        }

        Vector3D rCand;
        double errCand = std::numeric_limits<double>::infinity();
        bool inCand = false;
        if (evalPoint(yCand, rCand, errCand, inCand) && errCand < errSq) {
          y = yCand;
          r = rCand;
          errSq = errCand;
          inBounds = inCand;
          accepted = true;
          if (errSq < bestErrSq) {
            bestY = y;
            bestErrSq = errSq;
            bestInBounds = inBounds;
          }
          break;
        }
        alpha *= 0.5;
      }

      if (accepted) {
        lambda = std::max(lambda * 0.3, 1e-8);
        if (alpha * stepNorm < tolerance * 1e-3 && errSq <= tolSq * 4.0 && inBounds) {
          break;
        }
      } else {
        lambda *= 10.0;
        if (lambda > 1e8) {
          break;
        }
      }
    }

    if (bestInBounds && bestErrSq <= tolSq) {
      yOut = bestY;
      return true;
    }

    // Outside the forward field's image/FOV or unconverged:
    // Use the best in-domain iterate if it is reasonably close; otherwise fall back smoothly to global affine inverse.
    if (bestInBounds && bestErrSq <= std::max(tolSq * 100.0, 1.0)) {
      yOut = bestY;
      return false;
    }

    yOut = yAff;
    return false;
  }

  std::string Description() const override {
    std::ostringstream oss;
    oss << "DisplacementField [" << m_Size[0] << "x" << m_Size[1] << "x" << m_Size[2] << "]";
    return oss.str();
  }

 private:
  void FitGlobalAffine() {
    m_AffineInv.set_identity();

    constexpr std::size_t kSamplesPerAxis = 12;
    std::vector<Point3D> srcPts;
    std::vector<Point3D> dstPts;
    srcPts.reserve(kSamplesPerAxis * kSamplesPerAxis * kSamplesPerAxis);
    dstPts.reserve(kSamplesPerAxis * kSamplesPerAxis * kSamplesPerAxis);

    auto makeSamples = [kSamplesPerAxis](std::size_t n) -> std::vector<std::size_t> {
      std::vector<std::size_t> idx;
      if (n <= 1) {
        idx.push_back(0);
        return idx;
      }
      const std::size_t start = (n > 4) ? 1 : 0;
      const std::size_t end = (n > 4) ? (n - 2) : (n - 1);
      const std::size_t count = std::min(kSamplesPerAxis, end - start + 1);
      for (std::size_t i = 0; i < count; ++i) {
        const std::size_t pos =
            (count == 1) ? start : start + (i * (end - start)) / (count - 1);
        idx.push_back(pos);
      }
      return idx;
    };

    const auto xs = makeSamples(m_Size[0]);
    const auto ys = makeSamples(m_Size[1]);
    const auto zs = makeSamples(m_Size[2]);

    for (std::size_t k : zs) {
      for (std::size_t j : ys) {
        for (std::size_t i : xs) {
          const std::size_t offset = i + m_Size[0] * (j + m_Size[1] * k);
          const Vector3D &u = m_Buffer[offset];
          if (!std::isfinite(u[0]) || !std::isfinite(u[1]) || !std::isfinite(u[2])) {
            continue;
          }
          itk::Index<kDim> idx;
          idx[0] = static_cast<itk::IndexValueType>(i);
          idx[1] = static_cast<itk::IndexValueType>(j);
          idx[2] = static_cast<itk::IndexValueType>(k);
          Point3D p;
          m_Field->TransformIndexToPhysicalPoint(idx, p);
          Point3D q;
          for (unsigned int d = 0; d < kDim; ++d) {
            q[d] = p[d] + u[d];
          }
          srcPts.push_back(p);
          dstPts.push_back(q);
        }
      }
    }

    if (srcPts.size() < 8) {
      return;
    }

    const unsigned int n = static_cast<unsigned int>(srcPts.size());
    vnl_matrix<double> P(n, 4);
    vnl_matrix<double> Q(n, 3);
    for (unsigned int r = 0; r < n; ++r) {
      P(r, 0) = srcPts[r][0];
      P(r, 1) = srcPts[r][1];
      P(r, 2) = srcPts[r][2];
      P(r, 3) = 1.0;
      Q(r, 0) = dstPts[r][0];
      Q(r, 1) = dstPts[r][1];
      Q(r, 2) = dstPts[r][2];
    }

    vnl_svd<double> svd(P);
    if (svd.rank() < 4) {
      return;
    }
    vnl_matrix<double> M = svd.solve(Q);  // 4 x 3

    vnl_matrix_fixed<double, 4, 4> A;
    A.set_identity();
    for (unsigned int row = 0; row < 3; ++row) {
      for (unsigned int col = 0; col < 4; ++col) {
        A(row, col) = M(col, row);
      }
    }

    vnl_svd<double> svdA(A.as_matrix());
    if (svdA.rank() < 4) {
      return;
    }
    vnl_matrix<double> Ainv = svdA.inverse();
    for (unsigned int r = 0; r < 4; ++r) {
      for (unsigned int c = 0; c < 4; ++c) {
        if (!std::isfinite(Ainv(r, c))) {
          m_AffineInv.set_identity();
          return;
        }
        m_AffineInv(r, c) = Ainv(r, c);
      }
    }
  }

  inline Point3D ApplyAffineInv(const Point3D &x) const {
    Point3D y;
    for (unsigned int r = 0; r < 3; ++r) {
      y[r] = m_AffineInv(r, 0) * x[0] + m_AffineInv(r, 1) * x[1] +
             m_AffineInv(r, 2) * x[2] + m_AffineInv(r, 3);
    }
    return y;
  }

  FieldDoubleType::ConstPointer m_Field;
  const Vector3D *m_Buffer = nullptr;
  itk::Size<kDim> m_Size;
  double m_MinSpacing = 1.0;
  double m_MaxSpacing = 1.0;
  double m_FdStep = 0.5;
  double m_MaxStep = 50.0;
  vnl_matrix_fixed<double, 4, 4> m_AffineInv;
};

class GenericNumericalInverseLayer final : public InverseLayer {
 public:
  explicit GenericNumericalInverseLayer(TransformDoubleBase::ConstPointer fwdTransform)
      : m_Transform(std::move(fwdTransform)) {}

  bool InvertPoint(const Point3D &x,
                   Point3D &yOut,
                   double tolerance,
                   int maxIter) const override {
    const double tolSq = tolerance * tolerance;
    Point3D y = x;
    Point3D fy = m_Transform->TransformPoint(y);
    Vector3D r = x - fy;
    double errSq = r.GetSquaredNorm();

    double lambda = 1e-6;
    const double h = 0.5;

    for (int iter = 0; iter < maxIter && errSq > tolSq; ++iter) {
      vnl_matrix_fixed<double, 3, 3> J;
      for (unsigned int col = 0; col < kDim; ++col) {
        Point3D yp = y;
        Point3D ym = y;
        yp[col] += h;
        ym[col] -= h;
        Point3D fp = m_Transform->TransformPoint(yp);
        Point3D fm = m_Transform->TransformPoint(ym);
        for (unsigned int row = 0; row < kDim; ++row) {
          J(row, col) = (fp[row] - fm[row]) / (2.0 * h);
        }
      }

      vnl_vector_fixed<double, 3> rhs(r[0], r[1], r[2]);
      vnl_vector_fixed<double, 3> delta;
      vnl_matrix_fixed<double, 3, 3> JT = J.transpose();
      vnl_matrix_fixed<double, 3, 3> H = JT * J;
      for (unsigned int d = 0; d < kDim; ++d) {
        H(d, d) += lambda;
      }
      if (!Solve3x3(H, JT * rhs, delta)) {
        lambda *= 10.0;
        if (lambda > 1e8) break;
        continue;
      }

      bool accepted = false;
      double alpha = 1.0;
      for (int ls = 0; ls < 5; ++ls) {
        Point3D yCand;
        for (unsigned int d = 0; d < kDim; ++d) {
          yCand[d] = y[d] + alpha * delta[d];
        }
        Point3D fCand = m_Transform->TransformPoint(yCand);
        Vector3D rCand = x - fCand;
        double errCand = rCand.GetSquaredNorm();
        if (std::isfinite(errCand) && errCand < errSq) {
          y = yCand;
          r = rCand;
          errSq = errCand;
          accepted = true;
          break;
        }
        alpha *= 0.5;
      }

      if (accepted) {
        lambda = std::max(lambda * 0.3, 1e-8);
      } else {
        lambda *= 10.0;
        if (lambda > 1e8) break;
      }
    }

    yOut = y;
    return errSq <= tolSq;
  }

  std::string Description() const override {
    return std::string("GenericTransform (") + m_Transform->GetNameOfClass() + ")";
  }

 private:
  TransformDoubleBase::ConstPointer m_Transform;
};

// Recursively append inverse layers for a transform (handling CompositeTransform in ITK order).
// Note: In ITK, CompositeTransform::TransformPoint applies transforms in REVERSE queue order:
//   T(p) = T_0( T_1( ... T_{n-1}(p) ... ) )
// Therefore the inverse applies in FORWARD queue order:
//   T^{-1}(x) = T_{n-1}^{-1}( ... T_1^{-1}( T_0^{-1}(x) ) ... )
void AppendInverseLayers(const TransformDoubleBase *transform,
                         std::vector<std::unique_ptr<InverseLayer>> &layers) {
  if (!transform) {
    return;
  }

  if (const auto *composite = dynamic_cast<const CompositeDoubleType *>(transform)) {
    const std::size_t n = composite->GetNumberOfTransforms();
    for (std::size_t i = 0; i < n; ++i) {
      AppendInverseLayers(composite->GetNthTransformConstPointer(i), layers);
    }
    return;
  }

  if (const auto *dispTransform = dynamic_cast<const DispTransformDoubleType *>(transform)) {
    auto field = dispTransform->GetDisplacementField();
    if (!field) {
      throw std::runtime_error("DisplacementFieldTransform has null displacement field.");
    }
    layers.push_back(std::make_unique<DisplacementFieldInverseLayer>(field));
    return;
  }

  // Analytic inverse for linear / affine / rigid / translation transforms
  if (dynamic_cast<const itk::MatrixOffsetTransformBase<double, kDim, kDim> *>(transform) ||
      dynamic_cast<const itk::TranslationTransform<double, kDim> *>(transform)) {
    TransformDoubleBase::Pointer inv = transform->GetInverseTransform();
    if (!inv) {
      throw std::runtime_error(std::string("Transform ") + transform->GetNameOfClass() +
                               " is singular and cannot be inverted.");
    }
    layers.push_back(std::make_unique<AnalyticInverseLayer>(
        inv, std::string("Analytic (") + transform->GetNameOfClass() + ")"));
    return;
  }

  // Fallback: check if ITK provides an analytic inverse
  if (TransformDoubleBase::Pointer inv = transform->GetInverseTransform()) {
    layers.push_back(std::make_unique<AnalyticInverseLayer>(
        inv, std::string("Analytic (") + transform->GetNameOfClass() + ")"));
    return;
  }

  layers.push_back(std::make_unique<GenericNumericalInverseLayer>(transform));
}

std::vector<std::unique_ptr<InverseLayer>> LoadInversePipeline(const std::string &inputPath) {
  std::vector<std::unique_ptr<InverseLayer>> layers;

  if (IsNiftiPath(inputPath)) {
    auto reader = itk::ImageFileReader<FieldDoubleType>::New();
    reader->SetFileName(inputPath);
    reader->Update();
    FieldDoubleType::Pointer field = reader->GetOutput();
    if (!field) {
      throw std::runtime_error("Failed to read NIfTI displacement field: " + inputPath);
    }
    layers.push_back(std::make_unique<DisplacementFieldInverseLayer>(field));
    return layers;
  }

  auto reader = itk::TransformFileReaderTemplate<double>::New();
  reader->SetFileName(inputPath);
  reader->Update();

  const auto *transformList = reader->GetTransformList();
  if (!transformList || transformList->empty()) {
    throw std::runtime_error("No transforms found in file: " + inputPath);
  }

  for (const auto &base : *transformList) {
    const auto *tx = dynamic_cast<const TransformDoubleBase *>(base.GetPointer());
    if (!tx) {
      throw std::runtime_error("Unsupported transform dimensionality (expected 3D -> 3D): " +
                               std::string(base->GetNameOfClass()));
    }
    AppendInverseLayers(tx, layers);
  }

  if (layers.empty()) {
    throw std::runtime_error("Loaded transform contains no invertible components.");
  }
  return layers;
}

template <typename TOutPixel>
void ComputeAndWriteInverse(const std::vector<std::unique_ptr<InverseLayer>> &layers,
                            const itk::ImageBase<kDim> *refImage,
                            const Options &opts) {
  using OutVectorType = itk::Vector<TOutPixel, kDim>;
  using OutFieldType = itk::Image<OutVectorType, kDim>;

  auto outField = OutFieldType::New();
  outField->SetRegions(refImage->GetLargestPossibleRegion());
  outField->SetOrigin(refImage->GetOrigin());
  outField->SetSpacing(refImage->GetSpacing());
  outField->SetDirection(refImage->GetDirection());
  outField->Allocate();

  auto multiThreader = itk::MultiThreaderBase::New();
  if (opts.numThreads > 0) {
    multiThreader->SetNumberOfWorkUnits(opts.numThreads);
  }

  std::atomic<std::size_t> convergedCount{0};
  std::atomic<std::size_t> fallbackCount{0};

  const auto region = outField->GetLargestPossibleRegion();
  const auto size = region.GetSize();
  OutVectorType *outBuf = outField->GetBufferPointer();

  multiThreader->template ParallelizeImageRegion<kDim>(
      region,
      [&](const typename OutFieldType::RegionType &subRegion) {
        const auto start = subRegion.GetIndex();
        const auto subSize = subRegion.GetSize();

        std::size_t localConverged = 0;
        std::size_t localFallback = 0;

        for (itk::IndexValueType k = start[2]; k < start[2] + static_cast<itk::IndexValueType>(subSize[2]); ++k) {
          for (itk::IndexValueType j = start[1]; j < start[1] + static_cast<itk::IndexValueType>(subSize[1]); ++j) {
            const std::size_t rowBase =
                static_cast<std::size_t>(size[0]) *
                (static_cast<std::size_t>(j) + static_cast<std::size_t>(size[1]) * static_cast<std::size_t>(k));
            for (itk::IndexValueType i = start[0]; i < start[0] + static_cast<itk::IndexValueType>(subSize[0]); ++i) {
              itk::Index<kDim> idx;
              idx[0] = i;
              idx[1] = j;
              idx[2] = k;

              Point3D x;
              outField->TransformIndexToPhysicalPoint(idx, x);

              Point3D cur = x;
              bool allOk = true;
              for (const auto &layer : layers) {
                Point3D next;
                if (!layer->InvertPoint(cur, next, opts.tolerance, opts.maxIter)) {
                  allOk = false;
                }
                cur = next;
              }

              OutVectorType disp;
              for (unsigned int d = 0; d < kDim; ++d) {
                const double val = cur[d] - x[d];
                disp[d] = std::isfinite(val) ? static_cast<TOutPixel>(val) : static_cast<TOutPixel>(0);
              }
              outBuf[rowBase + static_cast<std::size_t>(i)] = disp;

              if (allOk) {
                ++localConverged;
              } else {
                ++localFallback;
              }
            }
          }
        }

        convergedCount.fetch_add(localConverged, std::memory_order_relaxed);
        fallbackCount.fetch_add(localFallback, std::memory_order_relaxed);
      },
      nullptr);

  if (opts.verbose) {
    const std::size_t total = convergedCount.load() + fallbackCount.load();
    const double pct = total > 0 ? (100.0 * static_cast<double>(convergedCount.load()) / static_cast<double>(total)) : 0.0;
    std::cout << "Inverted " << total << " voxels: " << convergedCount.load()
              << " converged (" << std::fixed << std::setprecision(2) << pct << "%), "
              << fallbackCount.load() << " outside-FOV/fallback.\n";
  }

  // Ensure output parent directory exists if specified
  const std::filesystem::path outPath(opts.outputPath);
  if (outPath.has_parent_path() && !outPath.parent_path().empty()) {
    std::filesystem::create_directories(outPath.parent_path());
  }

  if (IsNiftiPath(opts.outputPath)) {
    auto writer = itk::ImageFileWriter<OutFieldType>::New();
    writer->SetFileName(opts.outputPath);
    writer->SetInput(outField);
    writer->Update();
  } else {
    using OutDispTransformType = itk::DisplacementFieldTransform<TOutPixel, kDim>;
    auto dispTx = OutDispTransformType::New();
    dispTx->SetDisplacementField(outField);

    auto writer = itk::TransformFileWriterTemplate<TOutPixel>::New();
    writer->SetFileName(opts.outputPath);
    writer->SetInput(dispTx);
    writer->UseCompressionOn();
    writer->Update();
  }
}

}  // namespace

int main(int argc, char *argv[]) {
  Options opts;
  if (!ParseArgs(argc, argv, opts)) {
    PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }

  const auto tStart = std::chrono::steady_clock::now();

  try {
    // Read reference volume geometry (header only, no pixel data loaded)
    auto refReader = itk::ImageFileReader<itk::Image<float, kDim>>::New();
    refReader->SetFileName(opts.referencePath);
    refReader->UpdateOutputInformation();
    const auto *refImage = refReader->GetOutput();

    if (opts.verbose) {
      const auto sz = refImage->GetLargestPossibleRegion().GetSize();
      const auto sp = refImage->GetSpacing();
      std::cout << "Reference grid: [" << sz[0] << "x" << sz[1] << "x" << sz[2] << "], spacing=["
                << sp[0] << ", " << sp[1] << ", " << sp[2] << "]\n";
    }

    auto layers = LoadInversePipeline(opts.inputPath);
    if (opts.verbose) {
      std::cout << "Loaded transform pipeline (" << layers.size() << " inverse step(s)):\n";
      for (std::size_t i = 0; i < layers.size(); ++i) {
        std::cout << "  [" << i << "] " << layers[i]->Description() << "\n";
      }
    }

    if (opts.useDouble) {
      ComputeAndWriteInverse<double>(layers, refImage, opts);
    } else {
      ComputeAndWriteInverse<float>(layers, refImage, opts);
    }

    if (opts.verbose) {
      const auto tEnd = std::chrono::steady_clock::now();
      const double sec = std::chrono::duration<double>(tEnd - tStart).count();
      std::cout << "Done in " << std::fixed << std::setprecision(2) << sec << " s -> " << opts.outputPath << "\n";
    }
  } catch (const itk::ExceptionObject &e) {
    std::cerr << "ITK Error: " << e.GetDescription() << "\n";
    return EXIT_FAILURE;
  } catch (const std::exception &e) {
    std::cerr << "Error: " << e.what() << "\n";
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
