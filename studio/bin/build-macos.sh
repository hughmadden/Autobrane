#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STUDIO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${STUDIO_DIR}/build"

MAKE_DMG=0
CLEAN=0

for arg in "$@"; do
  case "${arg}" in
    --dmg) MAKE_DMG=1 ;;
    --clean) CLEAN=1 ;;
    -h|--help)
      echo "Usage: $0 [--clean] [--dmg]"
      echo "  --clean   Remove previous build directory before configuring"
      echo "  --dmg     Bundle Qt frameworks with macdeployqt and create Autobrane.dmg"
      exit 0
      ;;
    *)
      echo "Unknown option: ${arg}" >&2
      exit 1
      ;;
  esac
done

QMAKE=""
if command -v qmake6 >/dev/null 2>&1; then
  QMAKE="$(command -v qmake6)"
elif [[ -x "/opt/homebrew/opt/qt/bin/qmake6" ]]; then
  QMAKE="/opt/homebrew/opt/qt/bin/qmake6"
elif [[ -x "/opt/homebrew/opt/qt/bin/qmake" ]]; then
  QMAKE="/opt/homebrew/opt/qt/bin/qmake"
elif [[ -x "/usr/local/opt/qt/bin/qmake6" ]]; then
  QMAKE="/usr/local/opt/qt/bin/qmake6"
elif [[ -x "/usr/local/opt/qt/bin/qmake" ]]; then
  QMAKE="/usr/local/opt/qt/bin/qmake"
elif command -v qmake >/dev/null 2>&1; then
  QMAKE="$(command -v qmake)"
fi

if [[ -z "${QMAKE}" ]]; then
  echo "Error: Qt6 qmake6 not found. Install Qt6 via Homebrew: brew install qt" >&2
  exit 1
fi

QT_BIN_DIR="$(dirname "${QMAKE}")"
NCPU="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"

if [[ "${CLEAN}" -eq 1 ]]; then
  rm -rf "${BUILD_DIR}"
fi
mkdir -p "${BUILD_DIR}"

echo "[build-macos] Using qmake: ${QMAKE}"
cd "${BUILD_DIR}"
"${QMAKE}" "${STUDIO_DIR}/autobrane.pro" CONFIG+=release
make -j"${NCPU}"

APP_BUNDLE="${BUILD_DIR}/Autobrane.app"
if [[ ! -d "${APP_BUNDLE}" ]]; then
  echo "Error: expected app bundle not found at ${APP_BUNDLE}" >&2
  exit 1
fi

if [[ "${MAKE_DMG}" -eq 1 ]]; then
  MACDEPLOYQT="${QT_BIN_DIR}/macdeployqt"
  if [[ ! -x "${MACDEPLOYQT}" ]]; then
    MACDEPLOYQT="$(command -v macdeployqt || true)"
  fi
  if [[ -z "${MACDEPLOYQT}" ]]; then
    echo "Error: macdeployqt not found next to ${QMAKE}" >&2
    exit 1
  fi
  echo "[build-macos] Running macdeployqt (QML dir: ${STUDIO_DIR}/src)"
  "${MACDEPLOYQT}" "${APP_BUNDLE}" -qmldir="${STUDIO_DIR}/src" -dmg
  echo "[build-macos] Created DMG under ${BUILD_DIR}"
fi

echo ""
echo "[build-macos] Build complete: ${APP_BUNDLE}"
echo "Launch against a remote or co-located autobrane-serve instance:"
echo "  ${APP_BUNDLE}/Contents/MacOS/Autobrane --api-url http://<host>:8010"
