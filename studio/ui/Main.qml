import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Controls.Material

ApplicationWindow {
    id: win
    objectName: "studioWindow"
    width: 1360; height: 850
    minimumWidth: 920; minimumHeight: 620
    visible: true
    title: "Foresight Studio"
    font.family: "Segoe UI"
    font.pixelSize: 13
    Material.theme: Material.Dark
    Material.accent: "#61DCC3"
    color: "#0B1018"

    readonly property color bg: "#0B1018"
    readonly property color side: "#101722"
    readonly property color surface: "#131C29"
    readonly property color raised: "#1A2534"
    readonly property color line: "#2A3749"
    readonly property color ink: "#EAF1FA"
    readonly property color muted: "#A0AEC0"
    readonly property color accent: "#61DCC3"
    readonly property color amber: "#F1BB75"
    readonly property color danger: "#F18C99"
    property int page: 0
    property bool allowClose: false
    property bool compact: width < 1120
    property var snap: studio.snapshot
    property var run: studio.runtime
    property var jobs: studio.jobs
    property var resources: run.resources || ({})
    property string dataPath: ""
    property string modelId: ""
    property string forecastFilter: ""
    property string jobFilter: "All"
    property var chosenJob: null
    readonly property var sections: [
        {name:"Overview", sub:"Research workspace", icon:"01", group:"WORKSPACE"},
        {name:"Prediction", sub:"Probability & inference", icon:"02", group:"WORKSPACE"},
        {name:"Training Lab", sub:"Three-session research", icon:"03", group:"WORKSPACE"},
        {name:"Data Intelligence", sub:"Dataset collection", icon:"04", group:"WORKSPACE"},
        {name:"Research & Models", sub:"Registry & evidence", icon:"05", group:"WORKSPACE"},
        {name:"Operations", sub:"Queue & diagnostics", icon:"06", group:"SYSTEM"},
        {name:"Software Updates", sub:"Release management", icon:"07", group:"SYSTEM"}
    ]
    function value(v) { return v === undefined || v === null || v === "" ? "—" : String(v) }
    function percent(v) { return typeof v === "number" && isFinite(v) ? (v*100).toFixed(1)+"%" : "—" }
    function gb(v) { return typeof v === "number" ? (v/1073741824).toFixed(1)+" GB" : "—" }
    function friendly(v) {
        var names = {not_reported:"Not reported", reported:"Reported", available:"Available",
            empty:"Empty", unavailable:"Unavailable", error:"Error", partial:"Partial",
            not_configured:"Not configured", model_required:"Model required", model_mismatch:"Model mismatch",
            current:"Current", matured:"Matured", not_yet_matured:"Not yet matured",
            queued:"Queued", running:"Running", completed:"Completed", failed:"Failed",
            interrupted:"Interrupted", cancelled:"Cancelled", pass:"Pass", fail:"Fail", unknown:"Unknown"}
        return names[v] || value(v).replace(/_/g," ")
    }
    function tone(v) {
        if (["reported","available","completed","pass"].indexOf(v)>=0) return accent
        if (["failed","error","fail","interrupted","model_mismatch"].indexOf(v)>=0) return danger
        if (["queued","running","partial","unavailable","matured"].indexOf(v)>=0) return amber
        return muted
    }
    function count(state) { return jobs.filter(function(j){return j.state===state}).length }
    function go(n) { page=n }
    function useData(path,n) { dataPath=path; go(n) }
    function useModel(id) { modelId=id; go(1) }
    function jobPath(j) { return "jobs/"+j.id+"/prices.csv" }
    function datasets() { return jobs.filter(function(j){return j.state==="completed" && (j.kind==="demo" || j.kind==="market")}) }
    function activeJob() { return jobs.find(function(j){return j.id===run.active}) }
    function filteredForecasts() {
        var needle=forecastFilter.trim().toUpperCase()
        return (snap.forecasts||[]).filter(function(f){return !needle || String(f.symbol).toUpperCase().indexOf(needle)>=0})
    }
    function filteredJobs() {
        return jobs.filter(function(j){return jobFilter==="All" || j.state===jobFilter.toLowerCase()})
    }

    onClosing: function(close) {
        close.accepted=allowClose
        if (!allowClose) studio.shutdown()
    }
    Connections { target: studio; function onClosed() { win.allowClose=true; win.close() } }
    Shortcut { sequence:"Ctrl+1"; onActivated:win.go(0) }
    Shortcut { sequence:"Ctrl+2"; onActivated:win.go(1) }
    Shortcut { sequence:"Ctrl+3"; onActivated:win.go(2) }
    Shortcut { sequence:"Ctrl+4"; onActivated:win.go(3) }
    Shortcut { sequence:"Ctrl+5"; onActivated:win.go(4) }
    Shortcut { sequence:"Ctrl+6"; onActivated:win.go(5) }
    Shortcut { sequence:"Ctrl+7"; onActivated:win.go(6) }

    component Caption: Label {
        color: win.muted; font.pixelSize: 11; wrapMode: Text.Wrap
        Layout.fillWidth: true
    }
    component Body: Label {
        color: win.ink; font.pixelSize: 13; wrapMode: Text.Wrap
        Layout.fillWidth: true
    }
    component Head: Label {
        color: win.ink; font.pixelSize: 19; font.weight: Font.DemiBold
        Layout.fillWidth: true; wrapMode: Text.Wrap
    }
    component Eyebrow: Label {
        color: win.muted; font.pixelSize: 10; font.weight: Font.DemiBold
        font.letterSpacing: 1.1; Layout.fillWidth: true
    }
    component Rule: Rectangle { color: win.line; Layout.fillWidth: true; implicitHeight: 1 }
    component Panel: Rectangle {
        color: win.surface; border.color: win.line; border.width: 1; radius: 9
        Layout.fillWidth: true
    }
    component StudioButton: Button {
        id: btn
        property bool primary: false
        hoverEnabled: true
        implicitHeight: 36
        leftPadding: 14; rightPadding: 14
        font.pixelSize: 12; font.weight: Font.DemiBold
        contentItem: Label {
            text: btn.text; font: btn.font
            color: !btn.enabled ? win.muted : btn.primary ? "#09231E" : win.ink
            horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
        }
        background: Rectangle {
            radius: 6
            color: !btn.enabled ? win.raised : btn.primary ?
                (btn.down?"#3EB7A1":btn.hovered?"#85ECD7":win.accent) :
                (btn.down?"#26374A":btn.hovered?"#223044":win.raised)
            border.color: btn.activeFocus ? win.accent : (btn.primary && btn.enabled ? win.accent : win.line)
            border.width: btn.activeFocus ? 2 : 1
        }
    }
    component Field: TextField {
        id: fld
        Layout.fillWidth: true
        implicitHeight: 40
        color: win.ink; placeholderTextColor: win.muted
        selectByMouse: true; font.pixelSize: 13
        leftPadding: 12; rightPadding: 12
        background: Rectangle {
            color: win.bg; radius: 6; border.color: fld.activeFocus ? win.accent : win.line
            border.width: fld.activeFocus ? 2 : 1
        }
    }
    component StateChip: Rectangle {
        id: status
        property string code: ""
        property string label: win.friendly(code)
        property color tint: win.tone(code)
        implicitHeight: 24; implicitWidth: statusText.implicitWidth+26
        radius: 4; color: win.bg; border.color: win.line
        Row {
            anchors.centerIn: parent; spacing: 6
            Rectangle { width: 6; height: 6; radius: 3; color: status.tint; anchors.verticalCenter: parent.verticalCenter }
            Label { id: statusText; text: status.label; color: status.tint; font.pixelSize: 11 }
        }
    }
    component Metric: Panel {
        id: metric
        property string label: ""
        property string number: "—"
        property string detail: ""
        property color tint: win.ink
        implicitHeight: 112
        Layout.minimumWidth: 120
        ColumnLayout {
            anchors.fill: parent; anchors.margins: 14; spacing: 7
            Eyebrow { text: metric.label }
            Label { text: metric.number; color: metric.tint; font.pixelSize: 24; font.weight: Font.DemiBold; Layout.fillWidth: true; elide: Text.ElideRight }
            Caption { text: metric.detail; maximumLineCount: 2; elide: Text.ElideRight }
            Item { Layout.fillHeight: true }
        }
    }
    component Empty: Panel {
        id: empty
        property string heading: "Nothing to display yet"
        property string message: ""
        property string actionText: ""
        signal activated()
        implicitHeight: emptyColumn.implicitHeight+38
        ColumnLayout {
            id: emptyColumn
            anchors.left: parent.left; anchors.right: parent.right; anchors.verticalCenter: parent.verticalCenter
            anchors.margins: 18; spacing: 8
            Head { text: empty.heading; font.pixelSize: 16 }
            Caption { text: empty.message }
            StudioButton { visible: empty.actionText!==""; primary:true; text:empty.actionText; onClicked:empty.activated() }
        }
    }
    component WorkspacePage: ScrollView {
        id: scroll
        clip: true
        contentWidth: availableWidth
        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
        ScrollBar.vertical.policy: ScrollBar.AsNeeded
        Layout.fillWidth: true; Layout.fillHeight: true
    }
    component DataPicker: ColumnLayout {
        id: picker
        spacing: 6
        property string heading: "Price dataset"
        Eyebrow { text: picker.heading.toUpperCase() }
        ComboBox {
            id: datasetBox
            Layout.fillWidth: true; implicitHeight: 38
            model: win.datasets().map(function(j){return (j.kind==="demo"?"Synthetic demo · ":"Market data · ")+j.id.slice(0,8)})
            currentIndex: -1
            displayText: count ? "Choose a completed dataset…" : "No completed datasets"
            enabled: count>0
            onActivated: function(index) { win.dataPath=win.jobPath(win.datasets()[index]) }
        }
        Field {
            objectName: "datasetPath"
            placeholderText: "Or enter a workspace-relative CSV path"
            text: win.dataPath
            onTextEdited: win.dataPath=text
            Accessible.name: "Workspace-relative price dataset path"
        }
        Caption { text: "Only trusted CSV files inside this workspace are accepted." }
    }

    RowLayout {
        anchors.fill: parent; spacing: 0
        Rectangle {
            Layout.fillHeight: true; Layout.preferredWidth: win.compact?202:228
            color: win.side
            ColumnLayout {
                anchors.fill: parent; anchors.margins: 15; spacing: 5
                RowLayout {
                    Layout.topMargin: 7; Layout.bottomMargin: 12; spacing: 10
                    Rectangle {
                        width: 34; height: 34; radius: 7; color: "#17382F"; border.color: "#29584B"
                        Canvas {
                            anchors.fill: parent
                            onPaint: {
                                var c=getContext("2d"); c.clearRect(0,0,width,height); c.strokeStyle="#61DCC3"; c.lineWidth=2
                                c.beginPath(); c.moveTo(8,24); c.lineTo(14,15); c.lineTo(20,19); c.lineTo(26,9); c.stroke()
                            }
                        }
                    }
                    ColumnLayout {
                        spacing: 2
                        Label { text:"FORESIGHT"; color:win.ink; font.pixelSize:17; font.weight:Font.Bold; font.letterSpacing:1.3 }
                        Label { text:"S T U D I O"; color:win.muted; font.pixelSize:9 }
                    }
                }
                Rule {}
                Repeater {
                    model: win.sections
                    delegate: ColumnLayout {
                        required property var modelData
                        required property int index
                        Layout.fillWidth: true; spacing: 4
                        Eyebrow {
                            visible: index===0 || index===5
                            text:modelData.group; Layout.topMargin: 12; Layout.bottomMargin: 3
                        }
                        Button {
                            id: nav
                            objectName: "nav"+index
                            Layout.fillWidth:true; implicitHeight:42
                            text:modelData.name; hoverEnabled:true
                            Accessible.name:modelData.name
                            onClicked:win.go(index)
                            contentItem: RowLayout {
                                spacing: 9
                                Label { text:modelData.icon; color:win.page===index?win.accent:win.muted; font.pixelSize:10; font.weight:Font.DemiBold }
                                Label { text:modelData.name; color:win.page===index?win.ink:win.muted; font.pixelSize:12; Layout.fillWidth:true; elide:Text.ElideRight }
                            }
                            background: Rectangle {
                                radius:6; color:win.page===index?"#1B3435":nav.hovered?win.raised:"transparent"
                                border.color:nav.activeFocus?win.accent:"transparent"
                                Rectangle { visible:win.page===index; width:3; height:parent.height-12; radius:2; color:win.accent; anchors.left:parent.left; anchors.verticalCenter:parent.verticalCenter }
                            }
                            ToolTip.visible: hovered && win.compact
                            ToolTip.text: modelData.name+" (Ctrl+"+(index+1)+")"
                        }
                    }
                }
                Item { Layout.fillHeight:true }
                Rule {}
                StateChip { code:studio.connected?"available":"unavailable"; label:studio.connected?"Local runtime":"Disconnected" }
                Caption { text:"Local workspace  /  v"+studio.version }
                Caption { text:"Research only · No trading"; Layout.bottomMargin:4 }
            }
        }
        Rectangle { Layout.fillHeight:true; implicitWidth:1; color:win.line }
        ColumnLayout {
            Layout.fillWidth:true; Layout.fillHeight:true; spacing:0
            Rectangle {
                color:win.side; Layout.fillWidth:true; implicitHeight:62
                RowLayout {
                    anchors.fill:parent; anchors.leftMargin:22; anchors.rightMargin:22; spacing:12
                    ColumnLayout {
                        Layout.fillWidth:true; spacing:2
                        Eyebrow { text:win.sections[win.page].group+"  /  "+win.sections[win.page].name.toUpperCase() }
                        Label { text:win.sections[win.page].sub; color:win.ink; font.pixelSize:15; font.weight:Font.DemiBold }
                    }
                    StateChip { code:win.run.active?"running":studio.connected?"available":"unavailable"; label:win.run.active?"Job running":studio.connected?"Runtime ready":"Runtime offline" }
                    StudioButton { text:"Workspace"; onClicked:studio.open_workspace() }
                }
            }
            Rule {}
            StackLayout {
                id: stack
                objectName: "pageStack"
                Layout.fillWidth:true; Layout.fillHeight:true; Layout.margins:20
                currentIndex:win.page

                WorkspacePage {
                    objectName:"overviewPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        RowLayout {
                            Layout.fillWidth:true
                            ColumnLayout {
                                Layout.fillWidth:true; spacing:4
                                Head { text:"Research command center"; font.pixelSize:25 }
                                Caption { text:"Live local runtime · Recorded scientific evidence, never simulated." }
                            }
                            StudioButton { primary:true; text:"New dataset"; onClicked:win.go(3) }
                        }
                        GridLayout {
                            Layout.fillWidth:true; columns:win.compact?2:4; columnSpacing:10; rowSpacing:10
                            Metric { label:"FORECAST ORIGIN"; number:win.value(win.snap.origin); detail:win.snap.target_status?win.friendly(win.snap.target_status):"No report yet" }
                            Metric { label:"FORECAST COVERAGE"; number:win.value(win.snap.forecast_count); detail:"Abstentions: "+win.value(win.snap.abstentions) }
                            Metric { label:"JOBS IN VIEW"; number:String(win.count("queued")+win.count("running")); detail:win.run.active?"Execution in progress":"Queue ready"; tint:win.run.active?win.amber:win.ink }
                            Metric { label:"AVAILABLE RAM"; number:win.gb(win.resources.ram_available); detail:"System total "+win.gb(win.resources.ram_total); tint:win.resources.ram_available!==undefined && win.resources.ram_available<2147483648?win.amber:win.ink }
                        }
                        Empty {
                            visible:!win.snap.origin
                            heading:"Start your first research workflow"
                            message:"1. Collect market data or create a synthetic demo.  2. Train a model from the completed dataset.  3. Run a forecast and inspect its evidence."
                            actionText:"Open Data Intelligence"
                            onActivated:win.go(3)
                        }
                        Panel {
                            visible:!!win.run.waiting || (win.resources.ram_available!==undefined && win.resources.ram_available<2147483648)
                            implicitHeight:memoryContent.implicitHeight+28
                            ColumnLayout {
                                id:memoryContent; anchors.fill:parent; anchors.margins:14; spacing:5
                                Label { text:"RESOURCE ADVISORY"; color:win.amber; font.pixelSize:11; font.weight:Font.DemiBold }
                                Body { text:win.run.waiting || "Less than 2 GB of available RAM. Training may wait until more memory is available." }
                                Caption { text:"Close unused applications if a queued job cannot start. The runtime will not bypass admission limits." }
                            }
                        }
                        GridLayout {
                            Layout.fillWidth:true; columns:win.compact?1:2; columnSpacing:12; rowSpacing:12
                            Panel {
                                implicitHeight:evidenceColumn.implicitHeight+32
                                ColumnLayout {
                                    id:evidenceColumn; anchors.fill:parent; anchors.margins:16; spacing:9
                                    Head { text:"Intelligence evidence"; font.pixelSize:17 }
                                    Caption { text:"Report coverage, not a model quality score." }
                                    Repeater {
                                        model:win.snap.modules||[]
                                        delegate:RowLayout {
                                            required property var modelData
                                            Layout.fillWidth:true
                                            Body { text:modelData.name; Layout.fillWidth:true }
                                            StateChip { code:modelData.status }
                                        }
                                    }
                                    Caption { visible:!(win.snap.modules||[]).length; text:"Waiting for the first monitoring snapshot." }
                                }
                            }
                            Panel {
                                implicitHeight:systemColumn.implicitHeight+32
                                ColumnLayout {
                                    id:systemColumn; anchors.fill:parent; anchors.margins:16; spacing:10
                                    Head { text:"Source health"; font.pixelSize:17 }
                                    Caption { text:"Independent artifact availability." }
                                    Repeater {
                                        model:win.snap.sources||[]
                                        delegate:RowLayout {
                                            required property var modelData
                                            Layout.fillWidth:true
                                            Body { text:modelData.name.charAt(0).toUpperCase()+modelData.name.slice(1) }
                                            StateChip { code:modelData.status }
                                        }
                                    }
                                    Rule {}
                                    Eyebrow { text:"ACTIVE OPERATION" }
                                    Body { text:win.activeJob()?win.friendly(win.activeJob().kind)+" · "+win.activeJob().id.slice(0,8):"No active job" }
                                    StudioButton { text:"View operations"; onClicked:win.go(5) }
                                }
                            }
                        }
                        Panel {
                            visible:(win.snap.alerts||[]).length>0
                            implicitHeight:alertsColumn.implicitHeight+28
                            ColumnLayout {
                                id:alertsColumn; anchors.fill:parent; anchors.margins:14; spacing:7
                                Eyebrow { text:"MONITORING NOTES" }
                                Repeater {
                                    model:win.snap.alerts||[]
                                    delegate:Caption { required property string modelData; text:"• "+modelData }
                                }
                            }
                        }
                    }
                }

                WorkspacePage {
                    objectName:"predictionPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Prediction center"; font.pixelSize:25 }
                        Caption { text:"Native inference from a trusted registered model. No prospective ledger writes." }
                        Panel {
                            implicitHeight:predictForm.implicitHeight+32
                            ColumnLayout {
                                id:predictForm; anchors.fill:parent; anchors.margins:16; spacing:10
                                Head { text:"Configure forecast"; font.pixelSize:17 }
                                DataPicker {}
                                Eyebrow { text:"MODEL" }
                                ComboBox {
                                    Layout.fillWidth:true; implicitHeight:38
                                    model:(win.snap.models||[]).map(function(m){return m.model_id})
                                    currentIndex:-1
                                    displayText:count?"Select registered model…":"No registered models"
                                    enabled:count>0
                                    onActivated:function(index){win.modelId=(win.snap.models||[])[index].model_id}
                                }
                                Field { text:win.modelId; placeholderText:"24-character model ID"; onTextEdited:win.modelId=text; Accessible.name:"Model ID" }
                                RowLayout {
                                    StudioButton { text:"Queue forecast"; primary:true; enabled:studio.connected && win.dataPath.trim()!=="" && /^[a-f0-9]{24}$/.test(win.modelId); onClicked:studio.submit("forecast",JSON.stringify({prices:win.dataPath,model:win.modelId})) }
                                    StudioButton { text:"Browse models"; onClicked:win.go(4) }
                                    Item { Layout.fillWidth:true }
                                }
                            }
                        }
                        RowLayout {
                            Head { text:"Recorded probabilities"; font.pixelSize:18 }
                            StateChip { code:win.snap.target_status||""; label:win.snap.target_status?win.friendly(win.snap.target_status):"No report" }
                        }
                        Caption { text:"Origin "+win.value(win.snap.origin)+" · Displaying up to 100 native forecast rows; probability of upward move is not a trading instruction." }
                        Field { placeholderText:"Filter by ticker…"; text:win.forecastFilter; onTextEdited:win.forecastFilter=text; Accessible.name:"Filter forecasts" }
                        Empty { visible:win.filteredForecasts().length===0; heading:win.snap.origin?"No matching rows":"No forecast report"; message:win.snap.origin?"Change the ticker filter.":"Train or select a model and run a forecast to populate this panel." }
                        Panel {
                            visible:win.filteredForecasts().length>0
                            implicitHeight:48+Math.min(10,win.filteredForecasts().length)*52
                            ColumnLayout {
                                anchors.fill:parent; anchors.margins:12; spacing:6
                                RowLayout {
                                    Layout.fillWidth:true
                                    Eyebrow { text:"TICKER / TARGET"; Layout.preferredWidth:150 }
                                    Eyebrow { text:"P(UP)"; Layout.preferredWidth:160 }
                                    Eyebrow { text:"STATUS"; Layout.preferredWidth:100 }
                                }
                                Rule {}
                                ListView {
                                    Layout.fillWidth:true; Layout.fillHeight:true; clip:true; spacing:2
                                    model:win.filteredForecasts()
                                    ScrollBar.vertical:ScrollBar {}
                                    delegate:Rectangle {
                                        required property var modelData
                                        width:ListView.view.width; height:50; radius:4; color:index%2===0?win.raised:win.surface
                                        required property int index
                                        RowLayout {
                                            anchors.fill:parent; anchors.margins:8; spacing:10
                                            ColumnLayout {
                                                Layout.fillWidth:true; Layout.preferredWidth:150; spacing:2
                                                Body { text:win.value(modelData.symbol); font.weight:Font.DemiBold }
                                                Caption { text:win.value(modelData.target_session) }
                                            }
                                            RowLayout {
                                                Layout.fillWidth:true; Layout.preferredWidth:160; spacing:10
                                                Rectangle {
                                                    Layout.fillWidth:true; height:6; radius:3; color:win.bg
                                                    Rectangle { height:parent.height; radius:3; width:parent.width*(typeof modelData.p_up==="number"?Math.max(0,Math.min(1,modelData.p_up)):0); color:win.accent }
                                                }
                                                Label { text:win.percent(modelData.p_up); color:win.ink; font.weight:Font.DemiBold }
                                            }
                                            Item { Layout.fillWidth:true; Layout.preferredWidth:100; implicitHeight:24; StateChip { code:modelData.status; anchors.verticalCenter:parent.verticalCenter } }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                WorkspacePage {
                    objectName:"trainingPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Training lab"; font.pixelSize:25 }
                        Caption { text:"Native three-session research pipeline · Model promotion remains manual." }
                        RowLayout {
                            Metric { label:"HORIZON"; number:"3 sessions"; detail:"Existing engine policy" }
                            Metric { label:"AVAILABLE RAM"; number:win.gb(win.resources.ram_available); detail:"2 GB admission threshold for training" }
                            Metric { label:"TRAINING JOBS"; number:String(win.jobs.filter(function(j){return j.kind==="train" && (j.state==="queued"||j.state==="running")}).length); detail:"One native worker at a time" }
                        }
                        Panel {
                            implicitHeight:trainingForm.implicitHeight+32
                            ColumnLayout {
                                id:trainingForm; anchors.fill:parent; anchors.margins:16; spacing:11
                                Head { text:"New training job"; font.pixelSize:17 }
                                DataPicker {}
                                Eyebrow { text:"HOLDOUT START (OPTIONAL)" }
                                Field { id:holdout; placeholderText:"YYYY-MM-DD"; Accessible.name:"Optional holdout start" }
                                Caption { text:"The engine validates the holdout and tracks experimental history. A successful fit is not proof of predictive edge." }
                                RowLayout {
                                    StudioButton { primary:true; text:"Queue training"; enabled:studio.connected && win.dataPath.trim()!=="" && (!holdout.text||/^\d{4}-\d{2}-\d{2}$/.test(holdout.text)); onClicked:studio.submit("train",JSON.stringify({prices:win.dataPath,holdout_start:holdout.text})) }
                                    StudioButton { text:"View job queue"; onClicked:win.go(5) }
                                }
                            }
                        }
                        Empty { visible:!!win.run.waiting; heading:"Waiting for resources"; message:win.run.waiting||""; actionText:"View operations"; onActivated:win.go(5) }
                    }
                }

                WorkspacePage {
                    objectName:"dataPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Data intelligence"; font.pixelSize:25 }
                        Caption { text:"Collect native market datasets or use a clearly labeled synthetic dataset for smoke testing." }
                        Panel {
                            implicitHeight:marketForm.implicitHeight+32
                            ColumnLayout {
                                id:marketForm; anchors.fill:parent; anchors.margins:16; spacing:10
                                Head { text:"Market collection"; font.pixelSize:17 }
                                Eyebrow { text:"TICKERS (SPACE SEPARATED)" }
                                Field { id:symbols; placeholderText:"AAPL MSFT NVDA"; Accessible.name:"Ticker symbols" }
                                RowLayout {
                                    ColumnLayout { Layout.fillWidth:true; Eyebrow { text:"START DATE" } Field { id:startDate; placeholderText:"YYYY-MM-DD"; Accessible.name:"Start date" } }
                                    ColumnLayout { Layout.fillWidth:true; Eyebrow { text:"END DATE" } Field { id:endDate; placeholderText:"YYYY-MM-DD"; Accessible.name:"End date" } }
                                }
                                StudioButton {
                                    primary:true; text:"Queue data collection"
                                    enabled:studio.connected && symbols.text.trim()!=="" && /^\d{4}-\d{2}-\d{2}$/.test(startDate.text) && /^\d{4}-\d{2}-\d{2}$/.test(endDate.text) && startDate.text<endDate.text
                                    onClicked:studio.submit("market",JSON.stringify({symbols:symbols.text.trim().toUpperCase().split(/\s+/),start:startDate.text,end:endDate.text}))
                                }
                                Caption { text:"Dates and symbols are validated by the native runtime. Provider coverage and data rights are not certified." }
                            }
                        }
                        Panel {
                            implicitHeight:demoContent.implicitHeight+30
                            RowLayout {
                                id:demoContent; anchors.fill:parent; anchors.margins:15
                                ColumnLayout {
                                    Layout.fillWidth:true; spacing:5
                                    Head { text:"Synthetic demo"; font.pixelSize:16 }
                                    Caption { text:"Generate test prices without a market download. Not real market evidence." }
                                }
                                StudioButton { text:"Create demo"; enabled:studio.connected; onClicked:studio.submit("demo","{}") }
                            }
                        }
                        Head { text:"Completed datasets"; font.pixelSize:18 }
                        Empty { visible:win.datasets().length===0; heading:"No completed data jobs"; message:"Run market collection or a synthetic demo, then use the resulting dataset directly in Training Lab or Prediction." }
                        Repeater {
                            model:win.datasets()
                            delegate:Panel {
                                required property var modelData
                                implicitHeight:92
                                ColumnLayout {
                                    anchors.fill:parent; anchors.margins:12; spacing:7
                                    RowLayout {
                                        Body { text:(modelData.kind==="demo"?"Synthetic dataset":"Market dataset")+" · "+modelData.id.slice(0,8); font.weight:Font.DemiBold }
                                        StateChip { code:"completed" }
                                    }
                                    RowLayout {
                                        Caption { text:win.jobPath(modelData); elide:Text.ElideMiddle; maximumLineCount:1 }
                                        StudioButton { text:"Train"; onClicked:win.useData(win.jobPath(modelData),2) }
                                        StudioButton { text:"Predict"; onClicked:win.useData(win.jobPath(modelData),1) }
                                        StudioButton { text:"Copy path"; onClicked:studio.copy_text(win.jobPath(modelData)) }
                                    }
                                }
                            }
                        }
                    }
                }

                WorkspacePage {
                    objectName:"researchPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Research & models"; font.pixelSize:25 }
                        Caption { text:"Registry metadata and prospective outcomes. Evidence claims are not independently verified by this screen." }
                        RowLayout {
                            Metric { label:"MODELS IN VIEW"; number:win.value((win.snap.models||[]).length); detail:"Bounded registry view" }
                            Metric { label:"SETTLED OUTCOMES"; number:win.value(win.snap.ledger?win.snap.ledger.settled:null); detail:"Selected model only" }
                            Metric { label:"BRIER SCORE"; number:win.snap.ledger && typeof win.snap.ledger.brier==="number"?win.snap.ledger.brier.toFixed(4):"—"; detail:"Descriptive, not validated edge" }
                        }
                        Head { text:"Model registry"; font.pixelSize:18 }
                        Empty { visible:!(win.snap.models||[]).length; heading:"No registered models"; message:"Train the native model before choosing it for inference."; actionText:"Open Training Lab"; onActivated:win.go(2) }
                        Panel {
                            visible:(win.snap.models||[]).length>0
                            implicitHeight:Math.min(9,(win.snap.models||[]).length)*66+24
                            ListView {
                                anchors.fill:parent; anchors.margins:12; spacing:4; clip:true
                                model:win.snap.models||[]
                                ScrollBar.vertical:ScrollBar {}
                                delegate:Rectangle {
                                    required property var modelData
                                    width:ListView.view.width; height:62; color:win.raised; radius:5
                                    RowLayout {
                                        anchors.fill:parent; anchors.margins:10
                                        ColumnLayout {
                                            Layout.fillWidth:true
                                            Body { text:modelData.model_id; font.weight:Font.DemiBold; elide:Text.ElideMiddle; maximumLineCount:1 }
                                            Caption { text:"Version "+win.value(modelData.version)+" · "+win.value(modelData.horizon)+" sessions · Historical evidence: "+win.value(modelData.historical_evidence) }
                                        }
                                        StudioButton { text:"Copy ID"; onClicked:studio.copy_text(modelData.model_id) }
                                        StudioButton { primary:true; text:"Use model"; onClicked:win.useModel(modelData.model_id) }
                                    }
                                }
                            }
                        }
                    }
                }

                WorkspacePage {
                    objectName:"operationsPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Operations"; font.pixelSize:25 }
                        Caption { text:"Durable job queue and monitoring incidents · Latest 60 job records." }
                        RowLayout {
                            Metric { label:"QUEUED"; number:String(win.count("queued")); detail:"Waiting for admission" }
                            Metric { label:"RUNNING"; number:String(win.count("running")); detail:"Native worker"; tint:win.amber }
                            Metric { label:"COMPLETED"; number:String(win.count("completed")); detail:"In current view" }
                            Metric { label:"FAILED / INTERRUPTED"; number:String(win.count("failed")+win.count("interrupted")); detail:"Review before retrying"; tint:win.count("failed")+win.count("interrupted")?win.danger:win.ink }
                        }
                        Empty { visible:!!win.run.waiting; heading:"Resource admission"; message:win.run.waiting||"" }
                        RowLayout {
                            Head { text:"Execution history"; font.pixelSize:18 }
                            ComboBox { model:["All","Queued","Running","Completed","Failed","Interrupted","Cancelled"]; onActivated:function(index){win.jobFilter=textAt(index)}; implicitWidth:145 }
                        }
                        Empty { visible:!win.filteredJobs().length; heading:"No jobs in this view"; message:"Submit a dataset, training or prediction job, or change the filter." }
                        Panel {
                            visible:win.filteredJobs().length>0
                            implicitHeight:Math.min(7,win.filteredJobs().length)*67+24
                            ListView {
                                anchors.fill:parent; anchors.margins:12; clip:true; spacing:5
                                model:win.filteredJobs()
                                ScrollBar.vertical:ScrollBar {}
                                delegate:Rectangle {
                                    required property var modelData
                                    width:ListView.view.width; height:62; color:win.raised; radius:5
                                    RowLayout {
                                        anchors.fill:parent; anchors.margins:10; spacing:8
                                        ColumnLayout {
                                            Layout.fillWidth:true; spacing:3
                                            Body { text:win.friendly(modelData.kind)+"  /  "+modelData.id.slice(0,8); font.weight:Font.DemiBold }
                                            Caption { text:modelData.detail||modelData.created; maximumLineCount:1; elide:Text.ElideRight }
                                        }
                                        StateChip { code:modelData.state }
                                        StudioButton { text:"Details"; onClicked:{win.chosenJob=modelData; jobDialog.open()} }
                                        StudioButton { text:"Cancel"; visible:modelData.state==="queued"; onClicked:studio.cancel(modelData.id) }
                                    }
                                }
                            }
                        }
                        Head { text:"Monitoring incidents"; font.pixelSize:18 }
                        Empty { visible:!(win.snap.incidents||[]).length; heading:"No open incidents reported"; message:"This is the most recent monitoring view, not a guarantee that every subsystem is healthy." }
                        Repeater {
                            model:win.snap.incidents||[]
                            delegate:Panel {
                                required property var modelData
                                implicitHeight:70
                                RowLayout {
                                    anchors.fill:parent; anchors.margins:12
                                    ColumnLayout { Layout.fillWidth:true; Body { text:modelData.key } Caption { text:"Opened "+win.value(modelData.opened_at) } }
                                    StateChip { code:"fail"; label:String(modelData.occurrences)+" occurrences" }
                                }
                            }
                        }
                    }
                }

                WorkspacePage {
                    objectName:"updatesPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Software updates"; font.pixelSize:25 }
                        Caption { text:"Signed releases · Isolated installation · Startup health verification" }
                        Panel {
                            implicitHeight:releaseContent.implicitHeight+32
                            ColumnLayout {
                                id:releaseContent; anchors.fill:parent; anchors.margins:16; spacing:12
                                RowLayout {
                                    ColumnLayout {
                                        Layout.fillWidth:true
                                        Eyebrow { text:"INSTALLED VERSION" }
                                        Label { text:"Studio "+studio.version; color:win.ink; font.pixelSize:26; font.weight:Font.DemiBold }
                                    }
                                    StateChip { code:studio.update.status||""; label:win.friendly(studio.update.status) }
                                }
                                Rule {}
                                Body { text:studio.update.message||"No update information" }
                                StudioButton { primary:true; text:studio.update.status==="checking"?"Checking…":"Check for updates"; enabled:studio.update.status!=="checking"; onClicked:studio.check_update() }
                                Caption { text:"The configured channel is checked hourly. Installation waits for an idle workspace and restarts through the recovery launcher." }
                                CheckBox { text:"Automatically install verified updates when idle"; checked:studio.autoApply; enabled:studio.managed; onToggled:studio.set_auto_apply(checked) }
                                StudioButton { text:"Install verified update & restart"; primary:true; enabled:studio.updateReady; onClicked:studio.apply_update() }
                                Caption { visible:!studio.managed; text:"Launch from the installed Studio shortcut to enable update activation." }
                                Rule {}
                                Eyebrow { text:"PRIVATE RELEASE ACCESS" }
                                Field { id:trustKey; placeholderText:"Trusted Ed25519 public key (64 hex characters)"; Accessible.name:"Trusted release public key" }
                                Field { id:releaseToken; placeholderText:"GitHub read-only release token"; echoMode:TextInput.Password; Accessible.name:"GitHub release token" }
                                RowLayout {
                                    StudioButton { text:"Save release settings"; onClicked:{studio.configure_update(trustKey.text,releaseToken.text); releaseToken.clear(); trustKey.clear()} }
                                    StudioButton { text:"Remove saved token"; onClicked:studio.clear_token() }
                                }
                                Caption { text:"Use a public key verified independently of the release. The token is encrypted with Windows per-user DPAPI; never paste it into chat." }
                            }
                        }
                        Panel {
                            implicitHeight:workspaceContent.implicitHeight+32
                            ColumnLayout {
                                id:workspaceContent; anchors.fill:parent; anchors.margins:16; spacing:10
                                Head { text:"Workspace & trust"; font.pixelSize:17 }
                                Caption { text:"LOCAL WORKSPACE" }
                                Body { text:studio.workspacePath }
                                RowLayout {
                                    StudioButton { text:"Open folder"; onClicked:studio.open_workspace() }
                                    StudioButton { text:"Copy path"; onClicked:studio.copy_text(studio.workspacePath) }
                                }
                                Rule {}
                                Caption { text:"Trust root: updates/release-trust.pub next to the workspace. Models and research data are stored separately from the installed application. Back up before switching runtimes." }
                            }
                        }
                    }
                }
            }
            Rule {}
            Rectangle {
                Layout.fillWidth:true; implicitHeight:34; color:win.side
                RowLayout {
                    anchors.fill:parent; anchors.leftMargin:18; anchors.rightMargin:18; spacing:10
                    Rectangle { width:6; height:6; radius:3; color:studio.connected?win.accent:win.amber }
                    Label { text:studio.notice; color:win.muted; font.pixelSize:11; Layout.fillWidth:true; elide:Text.ElideRight }
                    Label { text:win.snap.generated_at?"Snapshot "+String(win.snap.generated_at).slice(11,19)+" UTC":"Awaiting snapshot"; color:win.muted; font.pixelSize:11 }
                }
            }
        }
    }
    Dialog {
        id:jobDialog
        title:"Job details"; modal:true; width:Math.min(540,win.width-60)
        anchors.centerIn:parent
        standardButtons:Dialog.Close
        ColumnLayout {
            width:parent.width; spacing:10
            Eyebrow { text:"JOB ID" }
            Body { text:win.chosenJob?win.chosenJob.id:"—" }
            StateChip { code:win.chosenJob?win.chosenJob.state:"" }
            Body { text:win.chosenJob?win.value(win.chosenJob.detail):"—" }
            Caption { text:"Created "+(win.chosenJob?win.value(win.chosenJob.created):"—") }
            Caption { text:"Native logs are stored in the job directory. A completed job is not proof of predictive skill." }
            RowLayout {
                StudioButton { text:"Copy ID"; enabled:!!win.chosenJob; onClicked:studio.copy_text(win.chosenJob.id) }
                StudioButton { text:"Open job folder"; enabled:!!win.chosenJob && win.chosenJob.state!=="queued"; onClicked:studio.open_job(win.chosenJob.id) }
            }
        }
    }
}
