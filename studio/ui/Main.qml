import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Controls.Material

ApplicationWindow {
    id: window
    width: 1280; height: 820
    minimumWidth: 980; minimumHeight: 650
    visible: true
    title: "Foresight Studio"
    Material.theme: Material.Dark
    Material.accent: "#58D6C2"
    color: "#0D131D"
    property int page: 0
    property bool allowClose: false
    property var sections: ["Overview", "Prediction", "Training Lab", "Data Intelligence", "Research & Models", "Operations", "Software Updates"]
    property var snap: studio.snapshot
    property var run: studio.runtime
    onClosing: function(close) {
        close.accepted = allowClose
        if (!allowClose) studio.shutdown()
    }
    Connections {
        target: studio
        function onClosed() { window.allowClose = true; window.close() }
    }
    component Pane: Rectangle {
        color: "#141E2C"; border.color: "#29384B"; radius: 10
        Layout.fillWidth: true
    }
    component H: Label { font.pixelSize: 22; font.weight: Font.DemiBold; color: "#F0F5FA" }
    component Muted: Label { color: "#9BADBF"; wrapMode: Text.Wrap; Layout.fillWidth: true }
    component Field: TextField { Layout.fillWidth: true; selectByMouse: true }
    component DataRow: Rectangle {
        required property string first
        required property string second
        color: "#172334"; radius: 5
        width: ListView.view.width; height: 40
        RowLayout {
            anchors.fill: parent; anchors.margins: 10
            Label { text: first; color: "#DDE9F2"; Layout.fillWidth: true; elide: Text.ElideRight }
            Label { text: second; color: "#83D6C9"; elide: Text.ElideRight; Layout.maximumWidth: 360 }
        }
    }
    RowLayout {
        anchors.fill: parent; spacing: 0
        Rectangle {
            Layout.fillHeight: true; Layout.preferredWidth: 238
            color: "#101A28"
            ColumnLayout {
                anchors.fill: parent; anchors.margins: 17; spacing: 10
                Label { text: "FORESIGHT"; font.pixelSize: 23; font.weight: Font.Bold; color: "#70E0CA"; font.letterSpacing: 2 }
                Muted { text: "RESEARCH & OPERATIONS" }
                Rectangle { Layout.fillWidth: true; height: 1; color: "#29384B" }
                Repeater {
                    model: window.sections
                    delegate: Button {
                        required property string modelData
                        required property int index
                        Layout.fillWidth: true
                        text: modelData
                        highlighted: window.page === index
                        onClicked: window.page = index
                    }
                }
                Item { Layout.fillHeight: true }
                Muted { text: studio.connected ? "● Local runtime online" : "○ Runtime offline" }
                Muted { text: "Studio " + studio.version + "\nResearch only · No trading" }
            }
        }
        ColumnLayout {
            Layout.fillWidth: true; Layout.fillHeight: true
            spacing: 12
            Rectangle {
                color: "#101A28"; Layout.fillWidth: true; height: 66
                RowLayout {
                    anchors.fill: parent; anchors.margins: 18
                    H { text: window.sections[window.page] }
                    Item { Layout.fillWidth: true }
                    Label { text: studio.connected ? "CONNECTED" : "OFFLINE"; color: studio.connected ? "#70E0CA" : "#F4B66D" }
                }
            }
            StackLayout {
                Layout.fillWidth: true; Layout.fillHeight: true; Layout.margins: 20
                currentIndex: window.page
                ColumnLayout {
                    spacing: 12
                    H { text: "Research workspace" }
                    Muted { text: "Latest recorded artifacts. Missing evidence is never simulated." }
                    RowLayout {
                        Layout.fillWidth: true
                        Repeater {
                            model: [
                                {name:"Forecast origin", value:window.snap.origin || "—"},
                                {name:"Forecast rows", value:window.snap.forecast_count ?? "—"},
                                {name:"Abstentions", value:window.snap.abstentions ?? "—"},
                                {name:"Available RAM", value:window.run.resources ? (window.run.resources.ram_available/1073741824).toFixed(1)+" GB" : "—"}
                            ]
                            delegate: Pane {
                                required property var modelData
                                height: 100
                                ColumnLayout {
                                    anchors.fill: parent; anchors.margins: 14
                                    Muted { text: modelData.name }
                                    H { text: String(modelData.value) }
                                }
                            }
                        }
                    }
                    H { text: "Intelligence evidence" }
                    ListView {
                        Layout.fillWidth: true; Layout.fillHeight: true; clip: true; spacing: 5
                        model: window.snap.modules || []
                        delegate: DataRow { required property var modelData; first: modelData.name; second: modelData.status }
                    }
                    Muted { text: (window.snap.alerts || []).join("\n") }
                }
                ColumnLayout {
                    H { text: "Forecast execution" }
                    Muted { text: "Read-only inference against a trusted local registered model. No prospective ledger writes." }
                    Field { id: predPrices; placeholderText: "Workspace relative CSV, e.g. jobs/<id>/prices.csv" }
                    Field { id: predModel; placeholderText: "24-character model ID" }
                    Button { text: "Queue forecast"; enabled: studio.connected; onClicked: studio.submit("forecast",JSON.stringify({prices:predPrices.text,model:predModel.text})) }
                    H { text: "Latest forecast panel" }
                    ListView {
                        Layout.fillHeight: true; Layout.fillWidth: true; clip: true; spacing: 5
                        model: window.snap.forecasts || []
                        delegate: DataRow {
                            required property var modelData
                            first: modelData.symbol + "   ·   " + modelData.target_session
                            second: (modelData.p_up*100).toFixed(1)+"% P(up)   /   "+modelData.status
                        }
                    }
                }
                ColumnLayout {
                    H { text: "Train the native three-session model" }
                    Muted { text: "Uses the existing research pipeline and shared experiment history. Heavy jobs are serialized; no automatic promotion." }
                    Field { id: trainPrices; placeholderText: "Workspace-relative price CSV" }
                    Field { id: holdout; placeholderText: "Optional holdout start (YYYY-MM-DD)" }
                    Button { text: "Queue training"; enabled: studio.connected; onClicked: studio.submit("train",JSON.stringify({prices:trainPrices.text,holdout_start:holdout.text})) }
                    Muted { text: window.run.waiting || "Resource admission checked before launch." }
                    Item { Layout.fillHeight: true }
                }
                ColumnLayout {
                    H { text: "Market data collection" }
                    Muted { text: "Downloads through the existing Foresight market adapter. Provider coverage and rights are not certified." }
                    Field { id: symbols; placeholderText: "AAPL MSFT NVDA" }
                    Field { id: start; placeholderText: "Start YYYY-MM-DD" }
                    Field { id: end; placeholderText: "End YYYY-MM-DD" }
                    Button { text: "Queue data collection"; enabled: studio.connected; onClicked: studio.submit("market",JSON.stringify({symbols:symbols.text.trim().toUpperCase().split(/\s+/),start:start.text,end:end.text})) }
                    Button { text: "Create synthetic demo dataset"; enabled: studio.connected; onClicked: studio.submit("demo","{}") }
                    Muted { text: "Completed dataset location: jobs/<job ID>/prices.csv. Synthetic data is not market evidence." }
                    Item { Layout.fillHeight: true }
                }
                ColumnLayout {
                    H { text: "Registered models" }
                    Muted { text: "Manifest metadata, not proof of predictive edge or checksum verification." }
                    ListView {
                        Layout.fillWidth: true; Layout.fillHeight: true; clip: true; spacing: 5
                        model: window.snap.models || []
                        delegate: DataRow {
                            required property var modelData
                            first: modelData.model_id
                            second: "v"+modelData.version+" · "+modelData.horizon+" sessions"
                        }
                    }
                    H { text: "Prospective evidence" }
                    Muted { text: "Settled: "+(window.snap.ledger?.settled ?? "—")+" | Brier: "+(window.snap.ledger?.brier ?? "—") }
                }
                ColumnLayout {
                    H { text: "Execution queue" }
                    Muted { text: window.run.waiting || "Running native writes are never forcibly cancelled by Studio." }
                    ListView {
                        Layout.fillWidth: true; Layout.fillHeight: true; clip: true; spacing: 5
                        model: window.run.jobs || []
                        delegate: Rectangle {
                            required property var modelData
                            width: ListView.view.width; height: 64; radius: 6; color: "#172334"
                            RowLayout {
                                anchors.fill: parent; anchors.margins: 10
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    Label { text: modelData.kind+"  ·  "+modelData.id; elide: Text.ElideRight; Layout.fillWidth: true }
                                    Muted { text: modelData.detail || modelData.created; elide: Text.ElideRight }
                                }
                                Label { text: modelData.state; color: "#83D6C9" }
                                Button { text: "Cancel"; visible: modelData.state==="queued"; onClicked: studio.cancel(modelData.id) }
                            }
                        }
                    }
                    H { text: "Incident summary" }
                    Muted { text: (window.snap.incidents || []).map(x=>x.key+" ("+x.occurrences+")").join("\n") || "No reported open incidents" }
                }
                ColumnLayout {
                    H { text: "Release management" }
                    Muted { text: "Installed Studio version: "+studio.version }
                    Muted { text: studio.update.message || "No update information" }
                    Button { text: "Check for updates"; enabled: studio.update.status !== "checking"; onClicked: studio.check_update() }
                    Muted { text: "Studio automatically checks the configured signed channel once per hour and stages verified installers. Automatic activation is not enabled in this candidate." }
                    Muted { text: "Trust root: updates/release-trust.pub next to the workspace. Never install unsigned updates." }
                    H { text: "Local workspace" }
                    Muted { text: studio.workspacePath }
                    Muted { text: "Workspace survives application upgrades. Keep a verified backup before changing runtimes." }
                    Item { Layout.fillHeight: true }
                }
            }
            Rectangle {
                color: "#101A28"; Layout.fillWidth: true; height: 45
                Label { anchors.fill: parent; anchors.margins: 12; text: studio.notice; elide: Text.ElideRight; color: "#A9BECE" }
            }
        }
    }
}
