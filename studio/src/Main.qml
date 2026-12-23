import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Autobrane 1.0

ApplicationWindow {
    id: win
    width: 1440
    height: 920
    minimumWidth: 960
    minimumHeight: 620
    visible: true
    title: qsTr("Autobrane")
    color: win.groundCol

    Material.theme: Material.Dark
    Material.accent: win.accentCol
    Material.roundedScale: theme.radius

    readonly property color groundCol: theme.studio.ground
    readonly property color panelCol: theme.studio.panel
    readonly property color cellCol: theme.studio.cell
    readonly property color borderCol: theme.studio.border
    readonly property color accentCol: theme.studio.accent
    readonly property color secondaryCol: theme.studio.secondary
    readonly property color accentFgCol: "#0d1119"

    property bool helpVisible: false
    property bool liveDrawerExpanded: false
    property string toastMessage: ""
    property bool toastIsError: false

    readonly property string activeModelTabId:
        (theme.activeTab > 0 && theme.activeTab < theme.tabs.length) ? theme.tabs[theme.activeTab].id : ""
    readonly property bool activeModelRemote:
        activeModelTabId.length > 0 && (engine.backends, engine.isRemoteBackend(activeModelTabId))
    readonly property bool awaitingRemoteInventory:
        engine.serverScopedUi && !engine.hasBackendInventory
    readonly property var visibleTabIndices: {
        var _s = engine.serverScopedUi
        var _x = engine.xenobraneAvailable
        var _m = engine.availableModels
        var out = []
        if (engine.xenobraneAvailable)
            out.push(0)
        for (var i = 1; i < theme.tabs.length; ++i) {
            if (engine.isModelAvailable(theme.tabs[i].id))
                out.push(i)
        }
        return out
    }
    readonly property bool textInputFocused:
        win.activeFocusItem !== null && typeof win.activeFocusItem.selectByMouse === "boolean"

    function ensureVisibleActiveTab() {
        var vis = win.visibleTabIndices
        if (!vis || vis.length === 0)
            return
        if (vis.indexOf(theme.activeTab) >= 0)
            return
        var activeIdx = engine.activeModel.length > 0 ? theme.indexForId(engine.activeModel) : -1
        if (activeIdx >= 0 && vis.indexOf(activeIdx) >= 0) {
            theme.activeTab = activeIdx
            return
        }
        theme.activeTab = vis[0]
    }

    function selectVisibleTabSlot(slot) {
        var vis = win.visibleTabIndices
        if (!vis || vis.length <= 1 || slot < 0 || slot >= vis.length)
            return
        theme.activeTab = vis[slot]
    }

    Component.onCompleted: ensureVisibleActiveTab()

    // Jump directly to a specific model tab and optionally a sub-page index (e.g. 1 = AUTOBRANE)
    function jumpToModelSubPage(modelId, subPageIndex) {
        var idx = theme.indexForId(modelId)
        if (idx <= 0)
            return
        theme.activeTab = idx
        var ws = modelRepeater.itemAt(idx - 1)
        if (ws) {
            if (subPageIndex !== undefined && subPageIndex >= 0)
                ws.currentSubPage = subPageIndex
            ws.refreshAutobraneLocks()
        }
    }

    function setXenobraneSubView(idx) {
        theme.activeTab = 0
        xenoRoot.subView = idx
    }

    function setModelLensTab(modelId, lensIdx) {
        jumpToModelSubPage(modelId, 3)
        var idx = theme.indexForId(modelId)
        if (idx > 0) {
            var ws = modelRepeater.itemAt(idx - 1)
            if (ws) ws.setLensTab(lensIdx)
        }
    }

    Connections {
        target: engine
        function onToast(message, isError) {
            win.toastMessage = message
            win.toastIsError = isError
            toastTimer.restart()
        }
        function onLiveSnapshotChanged() {
            var ppls = engine.liveTokenPpls
            if (!ppls || ppls.length === 0) return
            var start = Math.max(0, ppls.length - 64)
            for (var i = start; i < ppls.length; ++i) {
                var item = ppls[i]
                if (item && item.id >= 0 && item.text && item.text.length > 0) {
                    globalTapScope.registerTokenText(item.id, String(item.text))
                }
            }
        }
        function onStatusChanged() {
            if (globalTapScope.lastModelKey !== engine.activeModel) {
                globalTapScope.lastModelKey = engine.activeModel
                globalTapScope.clearDynamicTokens()
            }
            win.ensureVisibleActiveTab()
        }
        function onCapabilitiesChanged() {
            win.ensureVisibleActiveTab()
        }
    }

    // Single persistent global TapScope collector — binds to local AF_UNIX socket on local Linux,
    // or streams framed ITAP/ITOK over HTTP (/v1/taps/stream?fps=30) on macOS / remote hosts.
    TapScopeItem {
        id: globalTapScope
        property string lastModelKey: ""
        visible: false
        width: 1; height: 1
        socketPath: engine.tapStreamUrl.length > 0 ? "" : engine.tapSocketPath
        streamUrl: engine.tapStreamUrl
        accentColor: win.accentCol
        vocabPath: {
            var mid = engine.activeModel.length > 0 ? engine.activeModel : win.activeModelTabId
            var b = (mid.length > 0 && engine.backends) ? engine.backends[mid] : null
            if (!b) return ""
            if (b.space_pack_present && b.space_pack_path) return String(b.space_pack_path)
            if (b.model_dir) return String(b.model_dir) + "/tokenizer.json"
            return ""
        }
    }

    Timer {
        id: toastTimer
        interval: 4200
        onTriggered: win.toastMessage = ""
    }

    // Keyboard-first Omarchy shortcuts (guarded when typing in text fields)
    Shortcut {
        sequence: "Space"
        context: Qt.ApplicationShortcut
        enabled: engine.localServerControl && !win.textInputFocused && !(win.activeFocusItem instanceof AbstractButton) && !win.helpVisible
        onActivated: engine.toggleServer(win.activeModelTabId)
    }
    Shortcut {
        sequence: "L"
        context: Qt.ApplicationShortcut
        enabled: !win.activeModelRemote && !win.textInputFocused && engine.connected && win.activeModelTabId.length > 0 && !engine.swapping
        onActivated: engine.toggleModelLoaded(win.activeModelTabId)
    }
    Shortcut {
        sequence: "R"
        context: Qt.ApplicationShortcut
        enabled: engine.localServerControl && !win.textInputFocused && !engine.serverBusy
        onActivated: engine.restartServer(win.activeModelTabId)
    }
    Shortcut {
        sequence: "O"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.liveDrawerExpanded = !win.liveDrawerExpanded
    }
    Shortcut {
        sequence: "0"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused && engine.connected && win.activeModelTabId.length > 0
        onActivated: engine.resetSteering(win.activeModelTabId)
    }
    Shortcut { sequence: "?"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: win.helpVisible = !win.helpVisible }
    Shortcut {
        sequence: "Escape"
        context: Qt.ApplicationShortcut
        onActivated: {
            if (win.helpVisible) win.helpVisible = false
            else if (win.contentItem) win.contentItem.forceActiveFocus()
        }
    }
    Shortcut { sequence: "Q"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused; onActivated: Qt.quit() }
    Shortcut { sequence: "Ctrl+R"; context: Qt.ApplicationShortcut; onActivated: engine.refreshAll() }
    Shortcut { sequence: "1"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused && win.visibleTabIndices.length > 1; onActivated: win.selectVisibleTabSlot(0) }
    Shortcut { sequence: "2"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused && win.visibleTabIndices.length > 1; onActivated: win.selectVisibleTabSlot(1) }
    Shortcut { sequence: "3"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused && win.visibleTabIndices.length > 2; onActivated: win.selectVisibleTabSlot(2) }
    Shortcut { sequence: "4"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused && win.visibleTabIndices.length > 3; onActivated: win.selectVisibleTabSlot(3) }
    Shortcut { sequence: "5"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused && win.visibleTabIndices.length > 4; onActivated: win.selectVisibleTabSlot(4) }
    Shortcut { sequence: "6"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused && win.visibleTabIndices.length > 5; onActivated: win.selectVisibleTabSlot(5) }
    Shortcut { sequence: "7"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused && win.visibleTabIndices.length > 6; onActivated: win.selectVisibleTabSlot(6) }
    Shortcut { sequence: "8"; context: Qt.ApplicationShortcut; enabled: !win.textInputFocused && win.visibleTabIndices.length > 7; onActivated: win.selectVisibleTabSlot(7) }

    // Right-to-left languages mirror the window; Translator sets Qt.application.layoutDirection.
    Item {
        anchors.fill: parent
        LayoutMirroring.enabled: Qt.application.layoutDirection === Qt.RightToLeft
        LayoutMirroring.childrenInherit: true

        ColumnLayout {
            anchors.fill: parent
            spacing: 0

            StudioBar {
                Layout.fillWidth: true
                accent: win.accentCol
                modelId: win.activeModelTabId
                helpOpen: win.helpVisible
                onToggleHelp: win.helpVisible = !win.helpVisible
            }

            // ── REMOTE CONNECT PLACEHOLDER (avoids flashing multi-model Xenobrane before /status) ─
            Rectangle {
                visible: win.awaitingRemoteInventory
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: win.groundCol
                ColumnLayout {
                    anchors.centerIn: parent
                    spacing: 12
                    Text {
                        Layout.alignment: Qt.AlignHCenter
                        text: engine.lastError.length > 0
                              ? qsTr("Unable to reach %1").arg(engine.apiBaseUrl)
                              : qsTr("Connecting to %1…").arg(engine.apiBaseUrl)
                        font.pixelSize: 16; font.weight: Font.DemiBold
                        color: theme.textPrimary
                    }
                    Text {
                        visible: engine.lastError.length > 0
                        Layout.alignment: Qt.AlignHCenter
                        Layout.maximumWidth: 540
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        text: engine.lastError
                        font.family: "monospace"; font.pixelSize: 12
                        color: theme.textMuted
                    }
                    StudioButton {
                        Layout.alignment: Qt.AlignHCenter
                        text: qsTr("Reconnect")
                        accent: win.accentCol
                        primary: true
                        onClicked: engine.refreshAll()
                    }
                }
            }

            // ── MAIN WORKSPACE STACK (Tab 0 = Xenobrane, Tabs 1..7 = Model Workspaces) ───────────
            StackLayout {
                id: rootStack
                visible: !win.awaitingRemoteInventory
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: theme.activeTab

                XenobraneRootTab {
                    id: xenoRoot
                    groundCol: win.groundCol
                    panelCol: win.panelCol
                    cellCol: win.cellCol
                    borderCol: win.borderCol
                    accentCol: win.accentCol
                    secondaryCol: win.secondaryCol
                    accentFgCol: win.accentFgCol
                    onNavigateToModelAutobrane: function(modelId) {
                        win.jumpToModelSubPage(modelId, 1)
                    }
                }

                Repeater {
                    id: modelRepeater
                    model: theme.tabs.slice(1)
                    delegate: ModelWorkspace {
                        modelId: modelData.id
                        displayName: modelData.displayName
                        logoPath: modelData.logo
                        tabIndex: modelData.index
                        isActive: theme.activeTab === modelData.index
                        tapSource: globalTapScope
                        groundCol: modelData.studio.ground
                        panelCol: modelData.studio.panel
                        cellCol: modelData.studio.cell
                        borderCol: modelData.studio.border
                        accentCol: modelData.studio.accent
                        secondaryCol: modelData.studio.secondary
                        accentFgCol: win.accentFgCol
                    }
                }
            }

            // ── PERSISTENT COLLAPSIBLE LIVE OUTPUT DRAWER (O) ────────────────────────────────────
            LiveOutputDrawer {
                id: liveDrawer
                Layout.fillWidth: true
                expanded: win.liveDrawerExpanded
                onExpandedChanged: if (win.liveDrawerExpanded !== expanded) win.liveDrawerExpanded = expanded
                groundCol: win.groundCol
                panelCol: win.panelCol
                cellCol: win.cellCol
                borderCol: win.borderCol
                accentCol: win.accentCol
                secondaryCol: win.secondaryCol
            }
        }

        // Toast Notification Pill
        Rectangle {
            visible: win.toastMessage.length > 0
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.bottom
            anchors.bottomMargin: 18
            height: 34
            width: Math.min(parent.width - 48, toastTxt.implicitWidth + 28)
            radius: Math.min(6, theme.radius > 0 ? theme.radius : 6)
            color: win.toastIsError ? "#3B1219" : win.panelCol
            border.width: 1
            border.color: win.toastIsError ? "#EF4444" : win.accentCol
            z: 90

            Text {
                id: toastTxt
                anchors.centerIn: parent
                text: win.toastMessage
                font.family: "sans-serif"
                font.pixelSize: 13
                color: win.toastIsError ? "#FECACA" : theme.textPrimary
                elide: Text.ElideRight
                width: Math.min(implicitWidth, parent.width - 20)
            }
        }

        // Omarchy `?` Keyboard Shortcuts Overlay
        ShortcutsOverlay {
            anchors.fill: parent
            visible: win.helpVisible
            panelCol: win.panelCol
            cellCol: win.cellCol
            borderCol: win.borderCol
            accentCol: win.accentCol
            visibleTabCount: win.visibleTabIndices.length
            activeModelRemote: win.activeModelRemote
            onCloseRequested: win.helpVisible = false
            z: 100
        }
    }
}
