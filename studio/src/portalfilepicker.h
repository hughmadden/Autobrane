#pragma once

#include "filepicker.h"

#ifndef Q_OS_MACOS
#include <QDBusObjectPath>
#include <QVariantMap>
#endif

// Cross-platform native file picker:
//   - Linux: xdg-desktop-portal FileChooser over D-Bus
//   - macOS: native Cocoa open/save panels via QFileDialog
class PortalFilePicker : public FilePicker {
    Q_OBJECT

public:
    explicit PortalFilePicker(QObject *parent = nullptr);

    void openFile(const QString &title, const QString &tag = {}) override;
    void savePng(const QString &title, const QString &suggestedName) override;

#ifndef Q_OS_MACOS
private slots:
    void onPortalResponse(uint response, const QVariantMap &results);

private:
    enum class Mode { None, Open, Save };
    QString m_activeHandle;
    QString m_activeTag;
    Mode m_mode = Mode::None;
#endif
};
