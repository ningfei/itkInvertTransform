#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "itkAffineTransform.h"
#include "itkCompositeTransform.h"
#include "itkDisplacementFieldTransform.h"
#include "itkImage.h"
#include "itkImageFileReader.h"
#include "itkImageFileWriter.h"
#include "itkLinearInterpolateImageFunction.h"
#include "itkTransformFileReader.h"
#include "itkTransformFileWriter.h"
#include "itkVector.h"
#include "itkVectorLinearInterpolateImageFunction.h"

namespace {

constexpr unsigned int kDim = 3;
using Point3D = itk::Point<double, kDim>;
using Vector3D = itk::Vector<double, kDim>;
using FieldDoubleType = itk::Image<Vector3D, kDim>;
using RefImageType = itk::Image<float, kDim>;
using AffineType = itk::AffineTransform<double, kDim>;
using DispTxType = itk::DisplacementFieldTransform<double, kDim>;
using CompositeType = itk::CompositeTransform<double, kDim>;

int RunCli(const std::string &exe,
           const std::string &inPath,
           const std::string &refPath,
           const std::string &outPath,
           const std::string &extra = "") {
  std::string cmd = "\"" + exe + "\" -i \"" + inPath + "\" -r \"" + refPath +
                    "\" -o \"" + outPath + "\" " + extra;
  std::cout << "[CMD] " << cmd << "\n";
#ifdef _WIN32
  // cmd.exe strips the first and last quote when multiple quoted args exist
  cmd = "\"" + cmd + "\"";
#endif
  return std::system(cmd.c_str());
}

FieldDoubleType::DirectionType MakeObliqueDirection() {
  const double a = 0.25;  // ~14.3 deg around Z
  const double b = -0.15; // ~-8.6 deg around Y
  const double ca = std::cos(a), sa = std::sin(a);
  const double cb = std::cos(b), sb = std::sin(b);

  FieldDoubleType::DirectionType dir;
  dir(0, 0) = ca * cb;  dir(0, 1) = -sa; dir(0, 2) = ca * sb;
  dir(1, 0) = sa * cb;  dir(1, 1) = ca;  dir(1, 2) = sa * sb;
  dir(2, 0) = -sb;      dir(2, 1) = 0.0; dir(2, 2) = cb;
  return dir;
}

AffineType::Pointer MakeLargeAffine() {
  auto aff = AffineType::New();
  AffineType::MatrixType mat;
  const double th = 0.22;  // ~12.6 deg
  mat(0, 0) = 1.08 * std::cos(th);  mat(0, 1) = -0.95 * std::sin(th); mat(0, 2) = 0.04;
  mat(1, 0) = 1.05 * std::sin(th);  mat(1, 1) = 0.97 * std::cos(th);  mat(1, 2) = -0.03;
  mat(2, 0) = -0.02;                mat(2, 1) = 0.05;                 mat(2, 2) = 1.04;
  aff->SetMatrix(mat);

  AffineType::OffsetType offset;
  offset[0] = 35.0;
  offset[1] = -28.0;
  offset[2] = 42.0;
  aff->SetOffset(offset);
  return aff;
}

FieldDoubleType::Pointer MakeSmoothNonlinearField(const itk::Size<kDim> &size,
                                                  const Point3D &origin,
                                                  const FieldDoubleType::SpacingType &spacing,
                                                  const FieldDoubleType::DirectionType &dir,
                                                  const AffineType *embeddedAffine) {
  auto field = FieldDoubleType::New();
  FieldDoubleType::RegionType region;
  region.SetSize(size);
  field->SetRegions(region);
  field->SetOrigin(origin);
  field->SetSpacing(spacing);
  field->SetDirection(dir);
  field->Allocate();

  for (unsigned int k = 0; k < size[2]; ++k) {
    for (unsigned int j = 0; j < size[1]; ++j) {
      for (unsigned int i = 0; i < size[0]; ++i) {
        itk::Index<kDim> idx = {static_cast<itk::IndexValueType>(i),
                                static_cast<itk::IndexValueType>(j),
                                static_cast<itk::IndexValueType>(k)};
        Point3D p;
        field->TransformIndexToPhysicalPoint(idx, p);

        Point3D q = embeddedAffine ? embeddedAffine->TransformPoint(p) : p;
        // Smooth diffeomorphic sinusoidal warp (small enough Jacobian stays > 0)
        q[0] += 3.5 * std::sin(p[1] * 0.04) * std::cos(p[2] * 0.03);
        q[1] += 3.0 * std::cos(p[0] * 0.035) * std::sin(p[2] * 0.04);
        q[2] += 2.5 * std::sin((p[0] + p[1]) * 0.03);

        Vector3D u;
        for (unsigned int d = 0; d < kDim; ++d) {
          u[d] = q[d] - p[d];
        }
        field->SetPixel(idx, u);
      }
    }
  }
  return field;
}

RefImageType::Pointer MakeReferenceImage(const itk::Size<kDim> &size,
                                         const Point3D &origin,
                                         const RefImageType::SpacingType &spacing,
                                         const RefImageType::DirectionType &dir) {
  auto img = RefImageType::New();
  RefImageType::RegionType region;
  region.SetSize(size);
  img->SetRegions(region);
  img->SetOrigin(origin);
  img->SetSpacing(spacing);
  img->SetDirection(dir);
  img->Allocate(true);
  return img;
}

bool CheckNoNaNOrInf(const FieldDoubleType *field) {
  const auto sz = field->GetLargestPossibleRegion().GetSize();
  const auto *buf = field->GetBufferPointer();
  const std::size_t total = sz[0] * sz[1] * sz[2];
  for (std::size_t i = 0; i < total; ++i) {
    for (unsigned int d = 0; d < kDim; ++d) {
      if (!std::isfinite(buf[i][d])) {
        return false;
      }
    }
  }
  return true;
}

// Test 1: Pure displacement field (.nii.gz) with large embedded affine + nonlinear warp,
// inverted onto an oblique reference grid in a completely different physical space.
bool TestNiftiDisplacementFieldWithLargeAffine(const std::string &exe, const std::filesystem::path &dir) {
  std::cout << "\n=== Test 1: NIfTI Displacement Field (Large Affine + Nonlinear + Oblique Ref) ===\n";

  itk::Size<kDim> fwdSize = {32, 32, 32};
  Point3D fwdOrigin;
  fwdOrigin[0] = -40.0; fwdOrigin[1] = -40.0; fwdOrigin[2] = -40.0;
  FieldDoubleType::SpacingType fwdSpacing;
  fwdSpacing[0] = 2.5; fwdSpacing[1] = 2.5; fwdSpacing[2] = 2.5;
  FieldDoubleType::DirectionType fwdDir;
  fwdDir.SetIdentity();

  auto aff = MakeLargeAffine();
  auto fwdField = MakeSmoothNonlinearField(fwdSize, fwdOrigin, fwdSpacing, fwdDir, aff);

  const std::string fwdPath = (dir / "test1_fwd.nii.gz").string();
  {
    auto w = itk::ImageFileWriter<FieldDoubleType>::New();
    w->SetFileName(fwdPath);
    w->SetInput(fwdField);
    w->Update();
  }

  // Reference image lives in the image of the forward transform (shifted by ~[35,-28,42]) with oblique axes
  itk::Size<kDim> refSize = {24, 24, 24};
  Point3D refOrigin;
  refOrigin[0] = 10.0; refOrigin[1] = -50.0; refOrigin[2] = 15.0;
  RefImageType::SpacingType refSpacing;
  refSpacing[0] = 2.0; refSpacing[1] = 2.0; refSpacing[2] = 2.0;
  auto refDir = MakeObliqueDirection();
  auto refImg = MakeReferenceImage(refSize, refOrigin, refSpacing, refDir);

  const std::string refPath = (dir / "test1_ref.nii.gz").string();
  {
    auto w = itk::ImageFileWriter<RefImageType>::New();
    w->SetFileName(refPath);
    w->SetInput(refImg);
    w->Update();
  }

  const std::string invPath = (dir / "test1_inv.nii.gz").string();
  if (RunCli(exe, fwdPath, refPath, invPath, "--double -v") != 0) {
    std::cerr << "FAIL: CLI returned non-zero.\n";
    return false;
  }

  auto r = itk::ImageFileReader<FieldDoubleType>::New();
  r->SetFileName(invPath);
  r->Update();
  auto invField = r->GetOutput();

  if (!CheckNoNaNOrInf(invField)) {
    std::cerr << "FAIL: Output contains NaN or Inf.\n";
    return false;
  }

  // Verify round-trip error || T_fwd(T_inv(x)) - x || for interior voxels
  auto fwdInterp = itk::VectorLinearInterpolateImageFunction<FieldDoubleType, double>::New();
  fwdInterp->SetInputImage(fwdField);

  double maxErr = 0.0;
  double sumErr = 0.0;
  int tested = 0;

  for (unsigned int k = 3; k < refSize[2] - 3; ++k) {
    for (unsigned int j = 3; j < refSize[1] - 3; ++j) {
      for (unsigned int i = 3; i < refSize[0] - 3; ++i) {
        itk::Index<kDim> idx = {static_cast<itk::IndexValueType>(i),
                                static_cast<itk::IndexValueType>(j),
                                static_cast<itk::IndexValueType>(k)};
        Point3D x;
        invField->TransformIndexToPhysicalPoint(idx, x);
        Vector3D uInv = invField->GetPixel(idx);
        Point3D y = x + uInv;

        itk::ContinuousIndex<double, kDim> cidx;
        if (fwdField->TransformPhysicalPointToContinuousIndex(y, cidx) &&
            fwdInterp->IsInsideBuffer(cidx)) {
          Vector3D uFwd = fwdInterp->EvaluateAtContinuousIndex(cidx);
          Point3D xRec = y + uFwd;
          const double err = x.EuclideanDistanceTo(xRec);
          maxErr = std::max(maxErr, err);
          sumErr += err;
          ++tested;
        }
      }
    }
  }

  const double meanErr = tested > 0 ? sumErr / tested : 999.0;
  std::cout << "Test 1 interior points tested=" << tested
            << ", meanErr=" << meanErr << " mm, maxErr=" << maxErr << " mm\n";

  if (tested < 100 || maxErr > 2e-3) {
    std::cerr << "FAIL: Test 1 accuracy check failed.\n";
    return false;
  }
  return true;
}

// Test 2: CompositeTransform (.h5 = Affine + DisplacementField) inverted to both .nii.gz and .h5
bool TestCompositeH5Transform(const std::string &exe, const std::filesystem::path &dir) {
  std::cout << "\n=== Test 2: CompositeTransform (.h5) -> .nii.gz and .h5 ===\n";

  itk::Size<kDim> fwdSize = {28, 28, 28};
  Point3D fwdOrigin;
  fwdOrigin[0] = -35.0; fwdOrigin[1] = -35.0; fwdOrigin[2] = -35.0;
  FieldDoubleType::SpacingType fwdSpacing;
  fwdSpacing[0] = 2.5; fwdSpacing[1] = 2.5; fwdSpacing[2] = 2.5;
  FieldDoubleType::DirectionType fwdDir;
  fwdDir.SetIdentity();

  // Pure nonlinear warp (no affine embedded) + separate AffineTransform in CompositeTransform
  auto warpField = MakeSmoothNonlinearField(fwdSize, fwdOrigin, fwdSpacing, fwdDir, nullptr);
  auto dispTx = DispTxType::New();
  dispTx->SetDisplacementField(warpField);

  auto aff = MakeLargeAffine();

  // ITK CompositeTransform applies transforms in reverse order:
  // AddTransform(aff) [index 0], AddTransform(dispTx) [index 1] => T(y) = aff(dispTx(y))
  auto composite = CompositeType::New();
  composite->AddTransform(aff);
  composite->AddTransform(dispTx);

  const std::string compPath = (dir / "test2_composite.h5").string();
  {
    auto w = itk::TransformFileWriterTemplate<double>::New();
    w->SetFileName(compPath);
    w->SetInput(composite);
    w->UseCompressionOn();
    w->Update();
  }

  itk::Size<kDim> refSize = {20, 20, 20};
  Point3D refOrigin;
  refOrigin[0] = 12.0; refOrigin[1] = -48.0; refOrigin[2] = 18.0;
  RefImageType::SpacingType refSpacing;
  refSpacing[0] = 2.5; refSpacing[1] = 2.5; refSpacing[2] = 2.5;
  RefImageType::DirectionType refDir;
  refDir.SetIdentity();
  auto refImg = MakeReferenceImage(refSize, refOrigin, refSpacing, refDir);

  const std::string refPath = (dir / "test2_ref.nii.gz").string();
  {
    auto w = itk::ImageFileWriter<RefImageType>::New();
    w->SetFileName(refPath);
    w->SetInput(refImg);
    w->Update();
  }

  // Output as .nii.gz (float32 default)
  const std::string invNiiPath = (dir / "test2_inv.nii.gz").string();
  if (RunCli(exe, compPath, refPath, invNiiPath, "-v") != 0) {
    std::cerr << "FAIL: CLI failed for .h5 -> .nii.gz.\n";
    return false;
  }

  // Output as .h5
  const std::string invH5Path = (dir / "test2_inv.h5").string();
  if (RunCli(exe, compPath, refPath, invH5Path, "--double -v") != 0) {
    std::cerr << "FAIL: CLI failed for .h5 -> .h5.\n";
    return false;
  }

  // Verify .nii.gz output round-trip against ITK composite->TransformPoint(y)
  auto rNii = itk::ImageFileReader<FieldDoubleType>::New();
  rNii->SetFileName(invNiiPath);
  rNii->Update();
  auto invField = rNii->GetOutput();
  if (!CheckNoNaNOrInf(invField)) {
    std::cerr << "FAIL: .nii.gz output contains NaN or Inf.\n";
    return false;
  }

  double maxErrNii = 0.0;
  int tested = 0;
  for (unsigned int k = 3; k < refSize[2] - 3; ++k) {
    for (unsigned int j = 3; j < refSize[1] - 3; ++j) {
      for (unsigned int i = 3; i < refSize[0] - 3; ++i) {
        itk::Index<kDim> idx = {static_cast<itk::IndexValueType>(i),
                                static_cast<itk::IndexValueType>(j),
                                static_cast<itk::IndexValueType>(k)};
        Point3D x;
        invField->TransformIndexToPhysicalPoint(idx, x);
        Point3D y = x + invField->GetPixel(idx);
        Point3D xRec = composite->TransformPoint(y);
        maxErrNii = std::max(maxErrNii, x.EuclideanDistanceTo(xRec));
        ++tested;
      }
    }
  }
  std::cout << "Test 2 (.nii.gz float32) tested=" << tested << ", maxErr=" << maxErrNii << " mm\n";
  if (tested < 100 || maxErrNii > 2e-3) {
    std::cerr << "FAIL: Test 2 (.nii.gz) accuracy check failed.\n";
    return false;
  }

  // Verify .h5 output can be read back by ITK TransformFileReader
  auto rH5 = itk::TransformFileReaderTemplate<double>::New();
  rH5->SetFileName(invH5Path);
  rH5->Update();
  const auto *txList = rH5->GetTransformList();
  if (!txList || txList->empty()) {
    std::cerr << "FAIL: Could not read back .h5 output.\n";
    return false;
  }
  const auto *invTx = dynamic_cast<const DispTxType *>(txList->front().GetPointer());
  if (!invTx) {
    std::cerr << "FAIL: .h5 output is not DisplacementFieldTransform.\n";
    return false;
  }

  Point3D probe;
  probe[0] = 35.0; probe[1] = -25.0; probe[2] = 40.0;
  Point3D yProbe = invTx->TransformPoint(probe);
  Point3D xRec = composite->TransformPoint(yProbe);
  const double errH5 = probe.EuclideanDistanceTo(xRec);
  std::cout << "Test 2 (.h5 double) probe round-trip error=" << errH5 << " mm\n";
  if (errH5 > 2e-3) {
    std::cerr << "FAIL: Test 2 (.h5) accuracy check failed.\n";
    return false;
  }
  return true;
}

// Test 3: Oversized reference FOV (many voxels outside forward field domain) must produce zero NaNs/Infs
bool TestOversizedFovNoNaN(const std::string &exe, const std::filesystem::path &dir) {
  std::cout << "\n=== Test 3: Oversized Reference FOV (Boundary / Extrapolation Safety) ===\n";

  itk::Size<kDim> fwdSize = {16, 16, 16};
  Point3D fwdOrigin;
  fwdOrigin[0] = -15.0; fwdOrigin[1] = -15.0; fwdOrigin[2] = -15.0;
  FieldDoubleType::SpacingType fwdSpacing;
  fwdSpacing[0] = 2.0; fwdSpacing[1] = 2.0; fwdSpacing[2] = 2.0;
  FieldDoubleType::DirectionType fwdDir;
  fwdDir.SetIdentity();

  auto aff = MakeLargeAffine();
  auto fwdField = MakeSmoothNonlinearField(fwdSize, fwdOrigin, fwdSpacing, fwdDir, aff);

  const std::string fwdPath = (dir / "test3_fwd.nii.gz").string();
  {
    auto w = itk::ImageFileWriter<FieldDoubleType>::New();
    w->SetFileName(fwdPath);
    w->SetInput(fwdField);
    w->Update();
  }

  // Reference FOV is much larger than forward FOV
  itk::Size<kDim> refSize = {24, 24, 24};
  Point3D refOrigin;
  refOrigin[0] = -60.0; refOrigin[1] = -100.0; refOrigin[2] = -40.0;
  RefImageType::SpacingType refSpacing;
  refSpacing[0] = 8.0; refSpacing[1] = 8.0; refSpacing[2] = 8.0;
  RefImageType::DirectionType refDir;
  refDir.SetIdentity();
  auto refImg = MakeReferenceImage(refSize, refOrigin, refSpacing, refDir);

  const std::string refPath = (dir / "test3_ref.nii.gz").string();
  {
    auto w = itk::ImageFileWriter<RefImageType>::New();
    w->SetFileName(refPath);
    w->SetInput(refImg);
    w->Update();
  }

  const std::string invPath = (dir / "test3_inv.nii.gz").string();
  if (RunCli(exe, fwdPath, refPath, invPath, "-v") != 0) {
    std::cerr << "FAIL: CLI returned non-zero in Test 3.\n";
    return false;
  }

  auto r = itk::ImageFileReader<FieldDoubleType>::New();
  r->SetFileName(invPath);
  r->Update();
  auto invField = r->GetOutput();

  if (!CheckNoNaNOrInf(invField)) {
    std::cerr << "FAIL: Oversized FOV output contains NaN or Inf.\n";
    return false;
  }
  std::cout << "Test 3 passed: all voxels finite with smooth affine fallback outside FOV.\n";
  return true;
}

// Test 4: Float32 CompositeTransform (.h5, like antsRegistration --float) read and inverted
bool TestFloat32CompositeH5(const std::string &exe, const std::filesystem::path &dir) {
  std::cout << "\n=== Test 4: Float32 CompositeTransform (.h5) ===\n";

  using FieldFloatType = itk::Image<itk::Vector<float, kDim>, kDim>;
  using DispTxFloatType = itk::DisplacementFieldTransform<float, kDim>;
  using AffineFloatType = itk::AffineTransform<float, kDim>;
  using CompositeFloatType = itk::CompositeTransform<float, kDim>;

  itk::Size<kDim> fwdSize = {24, 24, 24};
  Point3D fwdOrigin;
  fwdOrigin[0] = -30.0; fwdOrigin[1] = -30.0; fwdOrigin[2] = -30.0;
  FieldFloatType::SpacingType fwdSpacing;
  fwdSpacing[0] = 2.5; fwdSpacing[1] = 2.5; fwdSpacing[2] = 2.5;
  FieldFloatType::DirectionType fwdDir;
  fwdDir.SetIdentity();

  auto warpField = FieldFloatType::New();
  FieldFloatType::RegionType region;
  region.SetSize(fwdSize);
  warpField->SetRegions(region);
  warpField->SetOrigin(fwdOrigin);
  warpField->SetSpacing(fwdSpacing);
  warpField->SetDirection(fwdDir);
  warpField->Allocate();

  for (unsigned int k = 0; k < fwdSize[2]; ++k) {
    for (unsigned int j = 0; j < fwdSize[1]; ++j) {
      for (unsigned int i = 0; i < fwdSize[0]; ++i) {
        itk::Index<kDim> idx = {static_cast<itk::IndexValueType>(i),
                                static_cast<itk::IndexValueType>(j),
                                static_cast<itk::IndexValueType>(k)};
        Point3D p;
        warpField->TransformIndexToPhysicalPoint(idx, p);
        itk::Vector<float, kDim> u;
        u[0] = static_cast<float>(2.5 * std::sin(p[1] * 0.04));
        u[1] = static_cast<float>(2.0 * std::cos(p[0] * 0.04));
        u[2] = static_cast<float>(1.5 * std::sin(p[2] * 0.04));
        warpField->SetPixel(idx, u);
      }
    }
  }

  auto dispTx = DispTxFloatType::New();
  dispTx->SetDisplacementField(warpField);

  auto aff = AffineFloatType::New();
  AffineFloatType::OffsetType offset;
  offset[0] = 15.0f; offset[1] = -12.0f; offset[2] = 20.0f;
  aff->SetOffset(offset);

  auto composite = CompositeFloatType::New();
  composite->AddTransform(aff);
  composite->AddTransform(dispTx);

  const std::string compPath = (dir / "test4_float_composite.h5").string();
  {
    auto w = itk::TransformFileWriterTemplate<float>::New();
    w->SetFileName(compPath);
    w->SetInput(composite);
    w->UseCompressionOn();
    w->Update();
  }

  itk::Size<kDim> refSize = {18, 18, 18};
  Point3D refOrigin;
  refOrigin[0] = -5.0; refOrigin[1] = -32.0; refOrigin[2] = 0.0;
  RefImageType::SpacingType refSpacing;
  refSpacing[0] = 2.5; refSpacing[1] = 2.5; refSpacing[2] = 2.5;
  RefImageType::DirectionType refDir;
  refDir.SetIdentity();
  auto refImg = MakeReferenceImage(refSize, refOrigin, refSpacing, refDir);

  const std::string refPath = (dir / "test4_ref.nii.gz").string();
  {
    auto w = itk::ImageFileWriter<RefImageType>::New();
    w->SetFileName(refPath);
    w->SetInput(refImg);
    w->Update();
  }

  const std::string invPath = (dir / "test4_inv.nii.gz").string();
  if (RunCli(exe, compPath, refPath, invPath, "-v") != 0) {
    std::cerr << "FAIL: CLI failed on float32 .h5 composite transform.\n";
    return false;
  }

  auto r = itk::ImageFileReader<FieldDoubleType>::New();
  r->SetFileName(invPath);
  r->Update();
  auto invField = r->GetOutput();
  if (!CheckNoNaNOrInf(invField)) {
    std::cerr << "FAIL: Test 4 output contains NaN or Inf.\n";
    return false;
  }

  double maxErr = 0.0;
  int tested = 0;
  for (unsigned int k = 3; k < refSize[2] - 3; ++k) {
    for (unsigned int j = 3; j < refSize[1] - 3; ++j) {
      for (unsigned int i = 3; i < refSize[0] - 3; ++i) {
        itk::Index<kDim> idx = {static_cast<itk::IndexValueType>(i),
                                static_cast<itk::IndexValueType>(j),
                                static_cast<itk::IndexValueType>(k)};
        Point3D x;
        invField->TransformIndexToPhysicalPoint(idx, x);
        Point3D y = x + invField->GetPixel(idx);
        itk::Point<float, kDim> yf;
        yf[0] = static_cast<float>(y[0]);
        yf[1] = static_cast<float>(y[1]);
        yf[2] = static_cast<float>(y[2]);
        auto xRecF = composite->TransformPoint(yf);
        Point3D xRec;
        xRec[0] = xRecF[0]; xRec[1] = xRecF[1]; xRec[2] = xRecF[2];
        maxErr = std::max(maxErr, x.EuclideanDistanceTo(xRec));
        ++tested;
      }
    }
  }
  std::cout << "Test 4 (float32 .h5) tested=" << tested << ", maxErr=" << maxErr << " mm\n";
  if (tested < 100 || maxErr > 2e-3) {
    std::cerr << "FAIL: Test 4 accuracy check failed.\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char *argv[]) {
  if (argc < 3) {
    std::cerr << "Usage: test_invert_transform <itkInvertTransform_exe> <work_dir>\n";
    return EXIT_FAILURE;
  }

  const std::string exe = argv[1];
  const std::filesystem::path workDir(argv[2]);
  std::filesystem::create_directories(workDir);

  bool ok = true;
  ok = TestNiftiDisplacementFieldWithLargeAffine(exe, workDir) && ok;
  ok = TestCompositeH5Transform(exe, workDir) && ok;
  ok = TestOversizedFovNoNaN(exe, workDir) && ok;
  ok = TestFloat32CompositeH5(exe, workDir) && ok;

  if (!ok) {
    std::cerr << "\nSome tests FAILED.\n";
    return EXIT_FAILURE;
  }
  std::cout << "\nAll tests PASSED.\n";
  return EXIT_SUCCESS;
}
