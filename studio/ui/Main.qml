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
    Material.theme: win.darkMode ? Material.Dark : Material.Light
    Material.accent: win.accent
    color: win.bg

    property bool darkMode: false
    property bool showTechnical: false
    property bool showAdvanced: false
    property bool showUpdateSettings: false
    readonly property color bg: darkMode ? "#101820" : "#F5F6F8"
    readonly property color side: darkMode ? "#17212C" : "#FFFFFF"
    readonly property color surface: darkMode ? "#1C2833" : "#FFFFFF"
    readonly property color raised: darkMode ? "#263443" : "#F1F4F7"
    readonly property color line: darkMode ? "#394855" : "#DDE3E9"
    readonly property color ink: darkMode ? "#EEF4F8" : "#182B3B"
    readonly property color muted: darkMode ? "#A7B6C6" : "#516477"
    readonly property color accent: darkMode ? "#83D6C9" : "#176C61"
    readonly property color amber: darkMode ? "#F1BB75" : "#92540D"
    readonly property color danger: darkMode ? "#F18C99" : "#AC3045"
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
    property string explanationSymbol: ""
    property string researchDataset: "market_us"
    property string researchCutoff: ""
    property string jobFilter: "All"
    property var chosenJob: null
    readonly property var sections: [
        {name:"Bosh sahifa", sub:"Ishni boshlash", icon:"01", group:"ISH JOYI"},
        {name:"Bashorat", sub:"Natijalarni ko‘rish", icon:"02", group:"ISH JOYI"},
        {name:"Model o‘rgatish", sub:"Model yaratish", icon:"03", group:"ISH JOYI"},
        {name:"Ma’lumot yig‘ish", sub:"Bozor narxlari", icon:"04", group:"ISH JOYI"},
        {name:"Modellar", sub:"Saqlangan modellar", icon:"05", group:"ISH JOYI"},
        {name:"Jarayonlar", sub:"Ishlar va holati", icon:"06", group:"SOZLAMALAR"},
        {name:"Yangilanishlar", sub:"Dastur versiyasi", icon:"07", group:"SOZLAMALAR"}
    ]
    function value(v) { return v === undefined || v === null || v === "" ? "—" : String(v) }
    function percent(v) { return typeof v === "number" && isFinite(v) ? (v*100).toFixed(1)+"%" : "—" }
    function gb(v) { return typeof v === "number" ? (v/1073741824).toFixed(1)+" GB" : "—" }
    function friendly(v) {
        var names = {demo:"Sinov ma’lumoti",market:"Ma’lumot yuklash",train:"Model o‘rgatish",warehouse_import:"Warehouse import",warehouse_market:"Warehouse market",warehouse_export:"Warehouse export",warehouse_health:"Warehouse health",warehouse_verify:"Warehouse verify",warehouse_forecast:"Warehouse bashorati",autonomous:"Autonomous Research",compare:"Model taqqoslash",review_baselines:"Baseline tahlili",review_experts:"Ekspert tahlili",forecast:"Bashorat",record:"Bashoratni qayd etish",settle:"Natijani tekshirish",staged:"Yangilanish tayyor",checking:"Tekshirilmoqda",unconfigured:"Sozlanmagan",blocked:"Yangilanish bloklangan",not_reported:"Hali ma’lumot yo‘q", reported:"Ma’lumot bor", available:"Mavjud",
            empty:"Bo‘sh", unavailable:"Mavjud emas", error:"Xato", partial:"Qisman",
            not_configured:"Sozlanmagan", model_required:"Model kerak", model_mismatch:"Model mos emas",
            current:"Eng yangi", matured:"Muddat tugagan", not_yet_matured:"Muddat tugamagan",
            queued:"Navbatda", running:"Bajarilmoqda", completed:"Tayyor", failed:"Xato",
            interrupted:"To‘xtagan", cancelled:"Bekor qilingan", pass:"O‘tdi", fail:"O‘tmadi", unknown:"Noma’lum"}
        return names[v] || value(v).replace(/_/g," ")
    }
    function tone(v) {
        if (["reported","available","completed","pass"].indexOf(v)>=0) return accent
        if (["failed","error","fail","interrupted","model_mismatch"].indexOf(v)>=0) return danger
        if (["queued","running","partial","unavailable","matured"].indexOf(v)>=0) return amber
        return muted
    }
    function nextStep() {
        if (!(snap.forecasts||[]).length && datasets().length===0 && !dataPath) return 0
        if (!(snap.models||[]).length) return 1
        if (!(snap.forecasts||[]).length) return 2
        return 3
    }
    function stepPage() { return [3,2,1,1][nextStep()] }
    function moduleName(n) {
        var m={"Data Intelligence":"Ma’lumotlar","Information Intelligence":"Yangilik va axborot","World-State & Feature Intelligence":"Bozor holati va omillar","Prediction Core":"Bashorat tizimi","Research & Validation":"Tadqiqot va sinov","Learning & Memory":"O‘rganish va xotira","report":"Bashorat hisoboti","registry":"Modellar ro‘yxati","ledger":"Natijalar tarixi"}
        return m[n] || n
    }
    function updateMessage() {
        var m={current:"Sizda eng yangi versiya o‘rnatilgan.",checking:"Yangi versiya qidirilmoqda…",staged:"Yangilanish tekshirildi. Ishlar tugagach o‘rnatilishi mumkin.",unconfigured:"Yangilanish kanalini bir marta sozlash kerak.",unavailable:"Hozir imzolangan yangilanish topilmadi.",blocked:"Oldingi yangilanish ishga tushmadi. Yangi versiya chiqishini kuting.",error:"Yangilanishni tekshirib bo‘lmadi. Batafsil ma’lumotni pastdan ko‘ring."}
        return m[studio.update.status] || "Yangilanish holati hali ma’lum emas."
    }
    function count(state) { return jobs.filter(function(j){return j.state===state}).length }
    function go(n) { page=n }
    function useData(path,n) { dataPath=path; go(n) }
    function useModel(id) { modelId=id; go(1) }
    function jobPath(j) { return "jobs/"+j.id+(j.kind==="warehouse_export"?"/snapshot.csv":"/prices.csv") }
    function datasets() { return jobs.filter(function(j){return j.state==="completed" && (j.kind==="demo" || j.kind==="market" || (j.kind==="warehouse_export" && String(j.detail||"").indexOf("Warehouse prices snapshot;")===0))}) }
    function activeJob() { return jobs.find(function(j){return j.id===run.active}) }
    function filteredForecasts() {
        var needle=forecastFilter.trim().toUpperCase()
        return (snap.forecasts||[]).filter(function(f){return !needle || String(f.symbol).toUpperCase().indexOf(needle)>=0})
    }
    function explainedForecast() {
        var rows=snap.forecasts||[]
        return rows.find(function(f){return f.symbol===explanationSymbol}) || rows[0] || ({})
    }
    function roleName(role) {
        return ({reference:"Asosiy model",cognitive_input:"Kognitiv ekspert",diagnostic_shadow:"Faqat diagnostika"})[role] || value(role)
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
        color: win.muted; font.pixelSize: 14; wrapMode: Text.Wrap
        Layout.fillWidth: true
    }
    component Body: Label {
        color: win.ink; font.pixelSize: 14; wrapMode: Text.Wrap
        Layout.fillWidth: true
    }
    component Head: Label {
        color: win.ink; font.pixelSize: 19; font.weight: Font.DemiBold
        Layout.fillWidth: true; wrapMode: Text.Wrap
    }
    component Eyebrow: Label {
        color: win.muted; font.pixelSize: 10; font.weight: Font.DemiBold
        font.letterSpacing: 0.4; Layout.fillWidth: true
    }
    component Rule: Rectangle { color: win.line; Layout.fillWidth: true; implicitHeight: 1 }
    component Panel: Rectangle {
        color: win.surface; border.color: win.line; border.width: 1; radius: 14
        Layout.fillWidth: true
    }
    component StudioButton: Button {
        id: btn
        property bool primary: false
        hoverEnabled: true
        implicitHeight: 42
        leftPadding: 14; rightPadding: 14
        font.pixelSize: 12; font.weight: Font.DemiBold
        contentItem: Label {
            text: btn.text; font: btn.font
            color: !btn.enabled ? win.muted : btn.primary ? (win.darkMode?"#09231E":"#FFFFFF") : win.ink
            horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
            elide: Text.ElideRight
        }
        background: Rectangle {
            radius: 9
            color: !btn.enabled ? win.raised : btn.primary ?
                (btn.down?(win.darkMode?"#68B6A9":"#12584E"):btn.hovered?(win.darkMode?"#A1E5DA":"#217D70"):win.accent) :
                (btn.down?win.line:btn.hovered?win.bg:win.raised)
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
            color: win.bg; radius: 9; border.color: fld.activeFocus ? win.accent : win.line
            border.width: fld.activeFocus ? 2 : 1
        }
    }
    component StateChip: Rectangle {
        id: status
        property string code: ""
        property string label: win.friendly(code)
        property color tint: win.tone(code)
        implicitHeight: 28; implicitWidth: statusText.implicitWidth+26
        radius: 12; color: win.bg; border.color: win.line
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
        implicitHeight: 116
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
        property string heading: "Hali ma’lumot yo‘q"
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
        property string heading: "1. Narx ma’lumotini tanlang"
        Eyebrow { text: picker.heading.toUpperCase() }
        ComboBox {
            id: datasetBox
            Layout.fillWidth: true; implicitHeight: 38
            model: win.datasets().map(function(j){return (j.kind==="demo"?"Sinov ma’lumoti · ":"Bozor ma’lumoti · ")+j.id.slice(0,8)})
            currentIndex: -1
            displayText: win.dataPath ? "Tanlangan: "+win.dataPath.split("/").slice(-2).join("/") : count ? "Tayyor ma’lumotni tanlang…" : "Hali tayyor ma’lumot yo‘q"
            enabled: count>0
            onActivated: function(index) { win.dataPath=win.jobPath(win.datasets()[index]) }
        }
        Field {
            visible:win.showAdvanced
            objectName: "datasetPath"
            placeholderText: "CSV fayl manzili"
            text: win.dataPath
            onTextEdited: win.dataPath=text
            Accessible.name: "Workspace-relative price dataset path"
        }
        StudioButton { text:win.showAdvanced?"Fayl manzilini yashirish":"Fayl manzilini qo‘lda kiritish"; onClicked:win.showAdvanced=!win.showAdvanced }
        Caption { visible:win.showAdvanced; text: "Faqat ish papkangiz ichidagi ishonchli CSV fayllar ishlatiladi." }
    }

    RowLayout {
        anchors.fill: parent; spacing: 0
        Rectangle {
            Layout.fillHeight: true; Layout.preferredWidth: win.compact?202:240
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
                                Label { text:modelData.name; color:win.page===index?win.ink:win.muted; font.pixelSize:14; Layout.fillWidth:true; elide:Text.ElideRight }
                            }
                            background: Rectangle {
                                radius:6; color:win.page===index?(win.darkMode?"#27453F":"#E3F1EC"):nav.hovered?win.raised:"transparent"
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
                StateChip { code:studio.connected?"available":"unavailable"; label:studio.connected?"Tizim ulangan":"Ulanmagan" }
                Caption { text:"Lokal dastur · v"+studio.version }
                Caption { text:"Tadqiqot uchun · Savdo qilmaydi"; Layout.bottomMargin:4 }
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
                    StateChip { code:win.run.active?"running":studio.connected?"available":"unavailable"; label:win.run.active?"Ish bajarilmoqda":studio.connected?"Tizim tayyor":"Tizim ulanmagan" }
                    StudioButton { text:win.darkMode?"Yorug‘":"Qorong‘i"; onClicked:win.darkMode=!win.darkMode }
                    StudioButton { text:"Ish papkasi"; onClicked:studio.open_workspace() }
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
                        Panel {
                            color:win.darkMode?"#213B36":"#E7F1EB"
                            border.color:win.darkMode?"#36554B":"#C9DED3"
                            implicitHeight:welcome.implicitHeight+40
                            ColumnLayout {
                                id:welcome
                                anchors.fill:parent; anchors.margins:20; spacing:9
                                Eyebrow { text:"FORESIGHT  /  SHAXSIY TADQIQOT" }
                                Head { text:"Bugun nima qilamiz?"; font.pixelSize:30 }
                                Body { text:["Avval bozor narxlarini yuklab oling. Foresight ularni model o‘rgatish uchun ishlatadi.","Ma’lumot tayyor. Endi modelni o‘rgating.","Model mavjud. Endi kelgusi 3 savdo kuni uchun bashorat oling.","Bashorat mavjud. Natijalarni ko‘ring yoki yangi ma’lumot bilan davom eting."][win.nextStep()] }
                                StudioButton { primary:true; text:["Ma’lumot yig‘ish","Model o‘rgatish","Bashorat olish","Natijalarni ko‘rish"][win.nextStep()]; onClicked:win.go(win.stepPage()) }
                            }
                        }
                        Head { text:"3 oddiy qadam"; font.pixelSize:20 }
                        GridLayout {
                            Layout.fillWidth:true; columns:win.compact?1:3; columnSpacing:12; rowSpacing:12
                            Repeater {
                                model:[{n:"01",title:"Ma’lumot yig‘ish",desc:"Aksiya narxlarini yuklang.",page:3,done:win.datasets().length>0},
                                       {n:"02",title:"Model o‘rgatish",desc:"Tizim narx tarixini o‘rganadi.",page:2,done:(win.snap.models||[]).length>0},
                                       {n:"03",title:"Bashorat olish",desc:"Ko‘tarilish ehtimolini ko‘ring.",page:1,done:(win.snap.forecasts||[]).length>0}]
                                delegate:Panel {
                                    required property var modelData
                                    implicitHeight:stepCol.implicitHeight+32
                                    ColumnLayout {
                                        id:stepCol; anchors.fill:parent; anchors.margins:16; spacing:8
                                        RowLayout {
                                            Label { text:modelData.n; color:win.accent; font.pixelSize:20; font.weight:Font.DemiBold }
                                            Item { Layout.fillWidth:true }
                                            StateChip { code:modelData.done?"completed":"unknown"; label:modelData.done?"Tayyor":"Boshlash" }
                                        }
                                        Head { text:modelData.title; font.pixelSize:18 }
                                        Caption { text:modelData.desc }
                                        StudioButton { text:"Ochish"; onClicked:win.go(modelData.page) }
                                    }
                                }
                            }
                        }
                        Head { text:"Hozirgi holat"; font.pixelSize:20 }
                        GridLayout {
                            Layout.fillWidth:true; columns:2; columnSpacing:12; rowSpacing:12
                            Metric { label:"Oxirgi bashorat"; number:win.value(win.snap.origin); detail:win.snap.origin?"Bashorat qilingan sana":"Hali natija yo‘q" }
                            Metric { label:"Natijalar soni"; number:win.value(win.snap.forecast_count); detail:"Hisoblanmagan: "+win.value(win.snap.abstentions) }
                            Metric { label:"Faol ishlar"; number:String(win.count("queued")+win.count("running")); detail:win.run.active?"Ish bajarilmoqda":"Navbat bo‘sh" }
                            Metric { label:"Bo‘sh xotira"; number:win.gb(win.resources.ram_available); detail:"Jami: "+win.gb(win.resources.ram_total); tint:win.resources.ram_available!==undefined && win.resources.ram_available<2147483648?win.amber:win.ink }
                        }
                        Panel {
                            visible:!!win.run.waiting || (win.resources.ram_available!==undefined && win.resources.ram_available<2147483648)
                            implicitHeight:memoryContent.implicitHeight+28
                            ColumnLayout {
                                id:memoryContent; anchors.fill:parent; anchors.margins:14; spacing:5
                                Label { text:"XOTIRA KAM"; color:win.amber; font.pixelSize:11; font.weight:Font.DemiBold }
                                Body { text:win.run.waiting || "Model o‘rgatish uchun kamida 2 GB bo‘sh xotira kerak." }
                                Caption { text:"Keraksiz dasturlarni yoping. Xotira yetguncha yangi ish boshlanmaydi." }
                            }
                        }
                        StudioButton { text:win.showTechnical?"Texnik tafsilotlarni yopish":"Texnik tafsilotlarni ko‘rish"; onClicked:win.showTechnical=!win.showTechnical }
                        GridLayout {
                            visible:win.showTechnical
                            Layout.fillWidth:true; columns:win.compact?1:2; columnSpacing:12; rowSpacing:12
                            Panel {
                                implicitHeight:evidenceColumn.implicitHeight+32
                                ColumnLayout {
                                    id:evidenceColumn; anchors.fill:parent; anchors.margins:16; spacing:9
                                    Head { text:"Tizim bo‘limlari"; font.pixelSize:17 }
                                    Caption { text:"Qaysi bo‘limlardan ma’lumot kelganini ko‘rsatadi, sifat bahosi emas." }
                                    Repeater {
                                        model:win.snap.modules||[]
                                        delegate:RowLayout {
                                            required property var modelData
                                            Layout.fillWidth:true
                                            Body { text:win.moduleName(modelData.name); Layout.fillWidth:true }
                                            StateChip { code:modelData.status }
                                        }
                                    }
                                    Caption { visible:!(win.snap.modules||[]).length; text:"Tizim holati olinmoqda…" }
                                }
                            }
                            Panel {
                                implicitHeight:systemColumn.implicitHeight+32
                                ColumnLayout {
                                    id:systemColumn; anchors.fill:parent; anchors.margins:16; spacing:10
                                    Head { text:"Manbalar holati"; font.pixelSize:17 }
                                    Caption { text:"Kerakli fayllar va natijalar mavjudligi." }
                                    Repeater {
                                        model:win.snap.sources||[]
                                        delegate:RowLayout {
                                            required property var modelData
                                            Layout.fillWidth:true
                                            Body { text:win.moduleName(modelData.name) }
                                            StateChip { code:modelData.status }
                                        }
                                    }
                                    Rule {}
                                    Eyebrow { text:"HOZIRGI ISH" }
                                    Body { text:win.activeJob()?win.friendly(win.activeJob().kind)+" · "+win.activeJob().id.slice(0,8):"Hozir ish bajarilmayapti" }
                                    StudioButton { text:"Jarayonlarni ko‘rish"; onClicked:win.go(5) }
                                }
                            }
                        }
                        Panel {
                            visible:win.showTechnical && (win.snap.alerts||[]).length>0
                            implicitHeight:alertsColumn.implicitHeight+28
                            ColumnLayout {
                                id:alertsColumn; anchors.fill:parent; anchors.margins:14; spacing:7
                                Eyebrow { text:"TIZIM XABARLARI" }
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
                        Head { text:"Bashorat olish"; font.pixelSize:25 }
                        Caption { text:"Saqlangan model va narx ma’lumotlari asosida kelgusi 3 savdo kuni uchun ehtimoliy natija oling. Oddiy bashorat tarixga yozilmaydi. Alohida tasdiqlangan qayd etish amali faqat Engine qabul qilgan joriy bashoratlarni Ledger’ga yozadi." }
                        Panel {
                            implicitHeight:predictForm.implicitHeight+32
                            ColumnLayout {
                                id:predictForm; anchors.fill:parent; anchors.margins:16; spacing:10
                                Head { text:"Bashoratni boshlash"; font.pixelSize:17 }
                                DataPicker {}
                                Eyebrow { text:"2. Modelni tanlang" }
                                Caption { text:"Model — avvalgi ma’lumotlardan o‘rgangan bashorat dasturi." }
                                ComboBox {
                                    Layout.fillWidth:true; implicitHeight:38
                                    model:(win.snap.models||[]).map(function(m,i){return "Model "+(i+1)+" · "+m.model_id.slice(0,8)})
                                    currentIndex:-1
                                    displayText:win.modelId?"Tanlangan model: "+win.modelId.slice(0,8):count?"Saqlangan modelni tanlang…":"Hali model yo‘q"
                                    enabled:count>0
                                    onActivated:function(index){win.modelId=(win.snap.models||[])[index].model_id}
                                }
                                Field { visible:win.showAdvanced; text:win.modelId; placeholderText:"Model ID (24 belgi)"; onTextEdited:win.modelId=text; Accessible.name:"Model ID" }
                                RowLayout {
                                    StudioButton { text:"Bashoratni boshlash"; primary:true; enabled:studio.connected && win.dataPath.trim()!=="" && /^[a-f0-9]{24}$/.test(win.modelId); onClicked:studio.submit("forecast",JSON.stringify({prices:win.dataPath,model:win.modelId})) }
                                    StudioButton { text:"Modellarni ko‘rish"; onClicked:win.go(4) }
                                    Item { Layout.fillWidth:true }
                                }
                                Rule {}
                                Caption { text:"Prospektiv tadqiqot: faqat haqiqiy, joriy savdo sessiyasi ma’lumotlari va mos model. Sinov modellari qabul qilinmaydi. Yozuv o‘zgarmas; muvaffaqiyatsiz ishni qayta boshlashdan oldin Ledger va loglarni tekshiring." }
                                CheckBox { id:recordConfirm; text:"Ledger’ga qayd etishni tasdiqlayman"; checked:false; Layout.fillWidth:true }
                                StudioButton { text:"Bashoratni hisoblash va qayd etish"; enabled:studio.connected && recordConfirm.checked && win.dataPath.trim()!=="" && /^[a-f0-9]{24}$/.test(win.modelId); onClicked:{studio.submit("record",JSON.stringify({prices:win.dataPath,model:win.modelId,confirm:true}));recordConfirm.checked=false} }
                            }
                        }
                        RowLayout {
                            Head { text:"Bashorat natijalari"; font.pixelSize:18 }
                            StateChip { code:win.snap.target_status||""; label:win.snap.target_status?win.friendly(win.snap.target_status):"Natija yo‘q" }
                        }
                        Caption { visible:!!win.snap.monitor_stale; text:"Monitoring uzilgan. Quyidagi ma’lumotlar eskirgan bo‘lishi mumkin."; color:win.danger }
                        Caption { text:"Hisobot modeli: "+win.value(win.snap.model)+" · Bashorat sanasi: "+win.value(win.snap.origin)+" · Eng ko‘pi 100 ta natija. Ko‘tarilish ehtimoli savdo tavsiyasi emas." }
                        Field { placeholderText:"Aksiya nomi bo‘yicha qidirish…"; text:win.forecastFilter; onTextEdited:win.forecastFilter=text; Accessible.name:"Filter forecasts" }
                        Empty { visible:win.filteredForecasts().length===0; heading:win.snap.origin?"Mos natija topilmadi":"Hali bashorat olinmagan"; message:win.snap.origin?"Qidiruv matnini o‘zgartiring.":"Ma’lumot va modelni tanlab, bashoratni boshlang." }
                        Panel {
                            visible:win.filteredForecasts().length>0
                            implicitHeight:48+Math.min(10,win.filteredForecasts().length)*52
                            ColumnLayout {
                                anchors.fill:parent; anchors.margins:12; spacing:6
                                RowLayout {
                                    Layout.fillWidth:true
                                    Eyebrow { text:"AKSIYA / SANA"; Layout.preferredWidth:150 }
                                    Eyebrow { text:"KO‘TARILISH EHTIMOLI"; Layout.preferredWidth:160 }
                                    Eyebrow { text:"HOLATI"; Layout.preferredWidth:100 }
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
                        Panel {
                            visible:(win.snap.forecasts||[]).length>0
                            implicitHeight:explainColumn.implicitHeight+32
                            ColumnLayout {
                                id:explainColumn; anchors.fill:parent; anchors.margins:16; spacing:8
                                Head { text:"Bashorat qanday shakllangan?"; font.pixelSize:18 }
                                ComboBox {
                                    Layout.fillWidth:true
                                    model:(win.snap.forecasts||[]).map(function(f){return f.symbol})
                                    onActivated:function(index){win.explanationSymbol=(win.snap.forecasts||[])[index].symbol}
                                    displayText:win.value(win.explainedForecast().symbol)
                                }
                                Caption { text:"Siyosat: "+win.value(win.explainedForecast().cognitive_policy)+" · Og‘irliklar Engine hisobotidan olinadi, qayta hisoblanmaydi." }
                                Caption { visible:!(win.explainedForecast().contributions||[]).length; text:"Bu hisobotda tasdiqlangan hissa metama’lumotlari mavjud emas." }
                                Repeater {
                                    model:win.explainedForecast().contributions||[]
                                    delegate:RowLayout {
                                        required property var modelData
                                        Layout.fillWidth:true
                                        Body { text:modelData.expert; Layout.preferredWidth:140 }
                                        Caption { text:win.roleName(modelData.role); Layout.fillWidth:true }
                                        Label { text:win.percent(modelData.weight); color:win.ink }
                                    }
                                }
                                Caption { text:"Bashoratdan tiyilish sabablari: "+((win.explainedForecast().abstention_reasons||[]).join(", ")||"—") }
                            }
                        }
                    }
                }

                WorkspacePage {
                    objectName:"trainingPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Model o‘rgatish"; font.pixelSize:25 }
                        Caption { text:"Tizim narx tarixidan qonuniyatlarni o‘rganadi. Model avtomatik tanlanmaydi." }
                        RowLayout {
                            Metric { label:"BASHORAT MUDDATI"; number:"3 savdo kuni"; detail:"Joriy model qoidasi" }
                            Metric { label:"BO‘SH XOTIRA"; number:win.gb(win.resources.ram_available); detail:"O‘rgatish uchun kamida 2 GB bo‘sh xotira" }
                            Metric { label:"O‘RGATISH ISHLARI"; number:String(win.jobs.filter(function(j){return j.kind==="train" && (j.state==="queued"||j.state==="running")}).length); detail:"Bir vaqtda bitta ish" }
                        }
                        Panel {
                            implicitHeight:trainingForm.implicitHeight+32
                            ColumnLayout {
                                id:trainingForm; anchors.fill:parent; anchors.margins:16; spacing:11
                                Head { text:"Yangi model yaratish"; font.pixelSize:17 }
                                DataPicker {}
                                StudioButton { text:win.showAdvanced?"Qo‘shimcha sozlamalarni yopish":"Qo‘shimcha sozlamalar"; onClicked:win.showAdvanced=!win.showAdvanced }
                                Eyebrow { visible:win.showAdvanced; text:"SINOV BOSHLANADIGAN SANA (IXTIYORIY)" }
                                Field { visible:win.showAdvanced; id:holdout; placeholderText:"YYYY-MM-DD"; Accessible.name:"Optional holdout start" }
                                Caption { visible:win.showAdvanced; text:"Bu sanadan keyingi ma’lumotlar modelni tekshirish uchun ajratiladi. Model o‘rgatilgani aniq bashoratni kafolatlamaydi." }
                                RowLayout {
                                    StudioButton { primary:true; text:"Model o‘rgatishni boshlash"; enabled:studio.connected && win.dataPath.trim()!=="" && (!holdout.text||/^\d{4}-\d{2}-\d{2}$/.test(holdout.text)); onClicked:studio.submit("train",JSON.stringify({prices:win.dataPath,holdout_start:holdout.text})) }
                                    StudioButton { text:"Jarayonlarni ko‘rish"; onClicked:win.go(5) }
                                }
                            }
                        }
                        Empty { visible:!!win.run.waiting; heading:"Xotira yoki joy kutilmoqda"; message:win.run.waiting||""; actionText:"Jarayonlarni ko‘rish"; onActivated:win.go(5) }
                    }
                }

                WorkspacePage {
                    objectName:"dataPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Ma’lumot yig‘ish"; font.pixelSize:25 }
                        Caption { text:"Haqiqiy bozor narxlarini yuklang yoki faqat sinov uchun sun’iy ma’lumot yarating." }
                        Panel {
                            implicitHeight:marketForm.implicitHeight+32
                            ColumnLayout {
                                id:marketForm; anchors.fill:parent; anchors.margins:16; spacing:10
                                Head { text:"Bozor narxlarini yuklash"; font.pixelSize:17 }
                                Eyebrow { text:"AKSIYA BELGILARI (BO‘SH JOY BILAN AJRATING)" }
                                Field { id:symbols; placeholderText:"AAPL MSFT NVDA"; Accessible.name:"Ticker symbols" }
                                RowLayout {
                                    ColumnLayout { Layout.fillWidth:true; Eyebrow { text:"BOSHLANISH SANASI" } Field { id:startDate; placeholderText:"YYYY-MM-DD"; Accessible.name:"Start date" } }
                                    ColumnLayout { Layout.fillWidth:true; Eyebrow { text:"TUGASH SANASI" } Field { id:endDate; placeholderText:"YYYY-MM-DD"; Accessible.name:"End date" } }
                                }
                                StudioButton {
                                    primary:true; text:"Ma’lumotni yuklash"
                                    enabled:studio.connected && symbols.text.trim()!=="" && /^\d{4}-\d{2}-\d{2}$/.test(startDate.text) && /^\d{4}-\d{2}-\d{2}$/.test(endDate.text) && startDate.text<endDate.text
                                    onClicked:studio.submit("market",JSON.stringify({symbols:symbols.text.trim().toUpperCase().split(/\s+/),start:startDate.text,end:endDate.text}))
                                }
                                Caption { text:"Sanalar va aksiya belgilari tekshiriladi. Manba barcha aksiyalarni qamrab olishi kafolatlanmaydi." }
                            }
                        }
                        Panel {
                            implicitHeight:demoContent.implicitHeight+30
                            RowLayout {
                                id:demoContent; anchors.fill:parent; anchors.margins:15
                                ColumnLayout {
                                    Layout.fillWidth:true; spacing:5
                                    Head { text:"Sinov ma’lumoti"; font.pixelSize:16 }
                                    Caption { text:"Sun’iy narxlar yaratadi. Haqiqiy bozor ma’lumoti emas." }
                                }
                                StudioButton { text:"Sinov ma’lumoti yaratish"; enabled:studio.connected; onClicked:studio.submit("demo","{}") }
                            }
                        }
                        Panel {
                            implicitHeight:warehouseForm.implicitHeight+32
                            ColumnLayout {
                                id:warehouseForm; anchors.fill:parent; anchors.margins:16; spacing:9
                                Head { text:"Data Intelligence Warehouse"; font.pixelSize:18 }
                                Caption { text:"Versiyalangan ma’lumotlar ombori. Har bir import yoki yuklash asl kuzatuv vaqtini saqlaydi. Natija va manifest ish papkasida." }
                                Field { text:win.researchDataset; onTextEdited:win.researchDataset=text; placeholderText:"Dataset ID" }
                                ComboBox { id:warehouseKind; model:["prices","events","vintages"]; Layout.fillWidth:true }
                                Field { id:warehouseFile; placeholderText:"Workspace ichidagi CSV manzili" }
                                StudioButton { text:"CSV import"; enabled:studio.connected && warehouseFile.text.trim()!==""; onClicked:studio.submit("warehouse_import",JSON.stringify({dataset:win.researchDataset,kind:warehouseKind.currentText,file:warehouseFile.text.trim()})) }
                                StudioButton { text:"Bozor ma’lumotini Warehouse’ga yig‘ish"; enabled:studio.connected && symbols.text.trim()!=="" && startDate.text!=="" && endDate.text!==""; onClicked:studio.submit("warehouse_market",JSON.stringify({dataset:win.researchDataset,symbols:symbols.text.trim().toUpperCase().split(/\s+/),start:startDate.text,end:endDate.text})) }
                                Field { text:win.researchCutoff; onTextEdited:win.researchCutoff=text; placeholderText:"Cutoff: YYYY-MM-DDTHH:MM:SS+00:00" }
                                StudioButton { text:"Snapshot eksport"; enabled:studio.connected && win.researchCutoff!==""; onClicked:studio.submit("warehouse_export",JSON.stringify({dataset:win.researchDataset,cutoff:win.researchCutoff})) }
                                RowLayout {
                                    StudioButton { text:"Warehouse holati"; enabled:studio.connected; onClicked:{studio.submit("warehouse_health","{}");win.go(5)} }
                                    StudioButton { text:"Butunlikni tekshirish"; enabled:studio.connected; onClicked:{studio.submit("warehouse_verify","{}");win.go(5)} }
                                }
                            }
                        }
                        Head { text:"Tayyor ma’lumotlar"; font.pixelSize:18 }
                        Empty { visible:win.datasets().length===0; heading:"Hali tayyor ma’lumot yo‘q"; message:"Avval ma’lumot yuklang yoki sinov ma’lumoti yarating. So‘ng uni model o‘rgatishda ishlating." }
                        Repeater {
                            model:win.datasets()
                            delegate:Panel {
                                required property var modelData
                                implicitHeight:92
                                ColumnLayout {
                                    anchors.fill:parent; anchors.margins:12; spacing:7
                                    RowLayout {
                                        Body { text:(modelData.kind==="demo"?"Sun’iy ma’lumot":modelData.kind==="warehouse_export"?"Warehouse snapshot":"Bozor ma’lumoti")+" · "+modelData.id.slice(0,8); font.weight:Font.DemiBold }
                                        StateChip { code:"completed" }
                                    }
                                    RowLayout {
                                        Caption { text:win.jobPath(modelData); elide:Text.ElideMiddle; maximumLineCount:1 }
                                        StudioButton { text:"O‘rgatish"; onClicked:win.useData(win.jobPath(modelData),2) }
                                        StudioButton { text:"Bashorat"; onClicked:win.useData(win.jobPath(modelData),1) }
                                        StudioButton { text:"Manzilni nusxalash"; onClicked:studio.copy_text(win.jobPath(modelData)) }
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
                        Head { text:"Saqlangan modellar"; font.pixelSize:25 }
                        Caption { text:"Modellar va ularning qayd etilgan natijalari. Bu ekran natijalarning mustaqil tekshirilganini kafolatlamaydi." }
                        RowLayout {
                            Metric { label:"MODELLAR SONI"; number:win.value((win.snap.models||[]).length); detail:"Ko‘rsatilgan modellar" }
                            Metric { label:"TEKSHIRILGAN NATIJALAR"; number:win.value(win.snap.ledger?win.snap.ledger.settled:null); detail:"Oxirgi hisobot modeli" }
                            Metric { label:"BRIER XATOLIK BAHOSI"; number:win.snap.ledger && typeof win.snap.ledger.brier==="number"?win.snap.ledger.brier.toFixed(4):"—"; detail:"Kamroq qiymat yaxshiroq; foyda kafolati emas" }
                        }
                        Caption { text:"Ledger holati: "+win.friendly(win.snap.ledger?win.snap.ledger.status:"unknown")+" · Hisobot modeli: "+win.value(win.snap.model) }
                        Panel {
                            implicitHeight:settleColumn.implicitHeight+32
                            ColumnLayout {
                                id:settleColumn; anchors.fill:parent; anchors.margins:16; spacing:8
                                Head { text:"Yetilgan bashoratlarni tekshirish"; font.pixelSize:18 }
                                Caption { text:"Tanlangan narx fayli asl sessiya va maqsad sessiyasini qamrashi kerak. Engine faqat yetilgan yozuvlarni tekshiradi; kelajak natijalari yoki tarixiy tuzatishlar majburan yozilmaydi. Bu amal mos barcha Ledger modellariga tatbiq etiladi." }
                                DataPicker {}
                                Caption { text:"Tekshirilmagan yetilgan natijalar (hisobot modeli): "+win.value(win.snap.ledger?win.snap.ledger.matured_unsettled:null) }
                                CheckBox { id:settleConfirm; text:"Natijalarni Ledger’da tekshirishni tasdiqlayman"; checked:false; Layout.fillWidth:true }
                                StudioButton { text:"Yetilgan natijalarni tekshirish"; enabled:studio.connected && settleConfirm.checked && win.dataPath.trim()!=="" && win.snap.ledger && ["available","empty"].indexOf(win.snap.ledger.status)>=0; onClicked:{studio.submit("settle",JSON.stringify({prices:win.dataPath}));settleConfirm.checked=false} }
                                StudioButton { text:"Jarayonlarni ko‘rish"; onClicked:win.go(5) }
                            }
                        }
                        Panel {
                            implicitHeight:autoForm.implicitHeight+32
                            ColumnLayout {
                                id:autoForm; anchors.fill:parent; anchors.margins:16; spacing:9
                                Head { text:"Autonomous Research"; font.pixelSize:18 }
                                Caption { text:"Bitta nazoratli sikl: joriy sessiya ma’lumoti, model bashorati, yetilgan natijalar, Ledger qaydi. Sessiya oynasi yopiq bo‘lsa yangi bashorat yozilmaydi. Avtomatik model almashtirish yo‘q." }
                                Caption { text:"Model: "+win.value(win.modelId)+" · Dataset: "+win.researchDataset }
                                Field { id:autoSymbols; placeholderText:"Modelning to‘liq aksiya ro‘yxati" }
                                Field { id:autoStart; placeholderText:"Tarix boshlanishi YYYY-MM-DD" }
                                CheckBox { id:continualResearch; text:"Yetilgan dalillar asosida native continual research (ixtiyoriy)"; checked:false; Layout.fillWidth:true }
                                CheckBox { id:autoConfirm; text:"Bir sikl va Ledger qaydini tasdiqlayman"; checked:false; Layout.fillWidth:true }
                                StudioButton { text:"Autonomous siklni boshlash"; primary:true; enabled:studio.connected && autoConfirm.checked && /^[a-f0-9]{24}$/.test(win.modelId) && autoSymbols.text.trim()!=="" && autoStart.text!==""; onClicked:{studio.submit("autonomous",JSON.stringify({dataset:win.researchDataset,model:win.modelId,symbols:autoSymbols.text.trim().toUpperCase().split(/\s+/),start:autoStart.text,confirm:true,continual_research:continualResearch.checked}));autoConfirm.checked=false;win.go(5)} }
                                Rule {}
                                Head { text:"Warehouse orqali bashorat"; font.pixelSize:16 }
                                Caption { text:"Kuzatilgan snapshotlar va aniq cutoff orqali native forecast. Sertifikatlanmagan manbalar abstain holatini saqlaydi." }
                                Field { id:eventDatasets; placeholderText:"Ixtiyoriy event dataset ID’lari (bo‘sh joy bilan)" }
                                StudioButton { text:"Warehouse bashoratini boshlash"; enabled:studio.connected && /^[a-f0-9]{24}$/.test(win.modelId) && win.researchCutoff!==""; onClicked:{studio.submit("warehouse_forecast",JSON.stringify({dataset:win.researchDataset,events:eventDatasets.text.trim()?eventDatasets.text.trim().split(/\s+/):[],model:win.modelId,cutoff:win.researchCutoff}));win.go(5)} }
                            }
                        }
                        Panel {
                            implicitHeight:labForm.implicitHeight+32
                            ColumnLayout {
                                id:labForm; anchors.fill:parent; anchors.margins:16; spacing:9
                                Head { text:"Experiment Lab"; font.pixelSize:18 }
                                Caption { text:"Faqat 2025 dan keyingi prospektiv, yetilgan Ledger natijalari. Modelni avtomatik tanlamaydi; dalil yetarli bo‘lmasa native test rad etadi. To‘liq natija result.json faylida." }
                                Field { id:champion; placeholderText:"Reference model ID (24 belgi)" }
                                Field { id:challenger; placeholderText:"Candidate model ID (24 belgi)" }
                                Field { id:reviewStart; placeholderText:"Boshlanish YYYY-MM-DD (2026+)" }
                                Field { id:reviewEnd; placeholderText:"Tugash YYYY-MM-DD" }
                                StudioButton { text:"Ikki modelni taqqoslash"; enabled:studio.connected && /^[a-f0-9]{24}$/.test(champion.text) && /^[a-f0-9]{24}$/.test(challenger.text) && reviewStart.text!=="" && reviewEnd.text!==""; onClicked:{studio.submit("compare",JSON.stringify({champion:champion.text,challenger:challenger.text,start:reviewStart.text,end:reviewEnd.text}));win.go(5)} }
                                StudioButton { text:"Baseline tahlili"; enabled:studio.connected && /^[a-f0-9]{24}$/.test(win.modelId) && reviewStart.text!=="" && reviewEnd.text!==""; onClicked:{studio.submit("review_baselines",JSON.stringify({model:win.modelId,start:reviewStart.text,end:reviewEnd.text}));win.go(5)} }
                                StudioButton { text:"Ekspertlar tahlili"; enabled:studio.connected && /^[a-f0-9]{24}$/.test(win.modelId) && reviewStart.text!=="" && reviewEnd.text!==""; onClicked:{studio.submit("review_experts",JSON.stringify({model:win.modelId,start:reviewStart.text,end:reviewEnd.text}));win.go(5)} }
                            }
                        }
                        Head { text:"Modellar ro‘yxati"; font.pixelSize:18 }
                        Empty { visible:!(win.snap.models||[]).length; heading:"Hali model yo‘q"; message:"Avval yangi model o‘rgating."; actionText:"Model o‘rgatish"; onActivated:win.go(2) }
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
                                            Caption { text:"Versiya: "+win.value(modelData.version)+" · "+win.value(modelData.horizon)+" savdo kuni · Tarixiy dalil: "+win.value(modelData.historical_evidence) }
                                        }
                                        StudioButton { text:"ID nusxalash"; onClicked:studio.copy_text(modelData.model_id) }
                                        StudioButton { primary:true; text:"Modelni tanlash"; onClicked:win.useModel(modelData.model_id) }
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
                        Head { text:"Jarayonlar"; font.pixelSize:25 }
                        Caption { text:"Yuklash, o‘rgatish va bashorat ishlarining oxirgi 60 ta yozuvi." }
                        RowLayout {
                            Metric { label:"NAVBATDA"; number:String(win.count("queued")); detail:"Boshlanishini kutmoqda" }
                            Metric { label:"BAJARILMOQDA"; number:String(win.count("running")); detail:"Hozir ishlayotgan"; tint:win.amber }
                            Metric { label:"TUGAGAN"; number:String(win.count("completed")); detail:"Ko‘rsatilgan ishlar" }
                            Metric { label:"MUAMMOLI"; number:String(win.count("failed")+win.count("interrupted")); detail:"Qayta boshlashdan oldin tekshiring"; tint:win.count("failed")+win.count("interrupted")?win.danger:win.ink }
                        }
                        Empty { visible:!!win.run.waiting; heading:"Xotira yoki disk joyi"; message:win.run.waiting||"" }
                        RowLayout {
                            Head { text:"Ishlar tarixi"; font.pixelSize:18 }
                            ComboBox { model:[{name:"Hammasi",code:"All"},{name:"Navbatda",code:"Queued"},{name:"Bajarilmoqda",code:"Running"},{name:"Tugagan",code:"Completed"},{name:"Xato",code:"Failed"},{name:"To‘xtagan",code:"Interrupted"},{name:"Bekor qilingan",code:"Cancelled"}]; textRole:"name"; valueRole:"code"; onActivated:function(index){win.jobFilter=currentValue}; implicitWidth:170 }
                        }
                        Empty { visible:!win.filteredJobs().length; heading:"Hozircha ish yo‘q"; message:"Yangi ish boshlang yoki filtrni o‘zgartiring." }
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
                                        StudioButton { text:"Tafsilotlar"; onClicked:{win.chosenJob=modelData; jobDialog.open()} }
                                        StudioButton { text:"Bekor qilish"; visible:modelData.state==="queued"; onClicked:studio.cancel(modelData.id) }
                                    }
                                }
                            }
                        }
                        Head { text:"Tizimdagi muammolar"; font.pixelSize:18 }
                        Empty { visible:!(win.snap.incidents||[]).length; heading:"Ochiq muammo qayd etilmagan"; message:"So‘nggi tekshiruv natijasi. Barcha tizimlar xatosiz ishlayotganiga kafolat emas." }
                        Repeater {
                            model:win.snap.incidents||[]
                            delegate:Panel {
                                required property var modelData
                                implicitHeight:70
                                RowLayout {
                                    anchors.fill:parent; anchors.margins:12
                                    ColumnLayout { Layout.fillWidth:true; Body { text:modelData.key } Caption { text:"Aniqlangan: "+win.value(modelData.opened_at) } }
                                    StateChip { code:"fail"; label:String(modelData.occurrences)+" marta" }
                                }
                            }
                        }
                    }
                }

                WorkspacePage {
                    objectName:"updatesPage"
                    ColumnLayout {
                        width:parent.width; spacing:15
                        Head { text:"Yangilanishlar"; font.pixelSize:25 }
                        Caption { text:"Yangi versiya xavfsiz tekshiriladi va eski versiya saqlanadi." }
                        Panel {
                            implicitHeight:releaseContent.implicitHeight+32
                            ColumnLayout {
                                id:releaseContent; anchors.fill:parent; anchors.margins:16; spacing:12
                                RowLayout {
                                    ColumnLayout {
                                        Layout.fillWidth:true
                                        Eyebrow { text:"O‘RNATILGAN VERSIYA" }
                                        Label { text:"Studio "+studio.version; color:win.ink; font.pixelSize:26; font.weight:Font.DemiBold }
                                    }
                                    StateChip { code:studio.update.status||""; label:win.friendly(studio.update.status) }
                                }
                                Rule {}
                                Body { text:win.updateMessage() }
                                StudioButton { primary:true; text:studio.update.status==="checking"?"Tekshirilmoqda…":"Yangilanishni tekshirish"; enabled:studio.update.status!=="checking"; onClicked:studio.check_update() }
                                Caption { text:"Dastur har soatda tekshiradi. Yangilanish faol ishlar tugagach o‘rnatiladi." }
                                CheckBox { text:"Avtomatik yangilanish"; checked:studio.autoApply; enabled:studio.managed; onToggled:studio.set_auto_apply(checked) }
                                StudioButton { text:"Yangilash va qayta ochish"; primary:true; enabled:studio.updateReady; onClicked:studio.apply_update() }
                                Caption { visible:!studio.managed; text:"Yangilash uchun dasturni odatiy yorliq orqali oching." }
                                Rule {}
                                StudioButton { text:win.showUpdateSettings?"Texnik sozlamalarni yopish":"Xavfsizlik va texnik sozlamalar"; onClicked:win.showUpdateSettings=!win.showUpdateSettings }
                                Caption { visible:win.showUpdateSettings; text:studio.update.message||"" }
                                Eyebrow { visible:win.showUpdateSettings; text:"XAVFSIZLIK SOZLAMALARI" }
                                Field { visible:win.showUpdateSettings; id:trustKey; placeholderText:"Tasdiqlangan ochiq imzolash kaliti (64 belgi)"; Accessible.name:"Trusted release public key" }
                                Field { visible:win.showUpdateSettings; id:releaseToken; placeholderText:"GitHub faqat o‘qish tokeni"; echoMode:TextInput.Password; Accessible.name:"GitHub release token" }
                                RowLayout {
                                    visible:win.showUpdateSettings
                                    StudioButton { text:"Sozlamalarni saqlash"; onClicked:{studio.configure_update(trustKey.text,releaseToken.text); releaseToken.clear(); trustKey.clear()} }
                                    StudioButton { text:"Tokenni o‘chirish"; onClicked:studio.clear_token() }
                                }
                                Caption { visible:win.showUpdateSettings; text:"Kalitni ishonchli manbadan oling. Token Windows orqali shifrlanadi; uni chatga yubormang." }
                            }
                        }
                        Panel {
                            implicitHeight:workspaceContent.implicitHeight+32
                            ColumnLayout {
                                id:workspaceContent; anchors.fill:parent; anchors.margins:16; spacing:10
                                Head { text:"Ish papkasi"; font.pixelSize:17 }
                                Caption { text:"MA’LUMOTLAR SAQLANADIGAN JOY" }
                                Body { text:studio.workspacePath }
                                RowLayout {
                                    StudioButton { text:"Papkani ochish"; onClicked:studio.open_workspace() }
                                    StudioButton { text:"Manzilni nusxalash"; onClicked:studio.copy_text(studio.workspacePath) }
                                }
                                Rule {}
                                Caption { text:"Modellar va ma’lumotlar dasturdan alohida saqlanadi. Muhim ma’lumotlaringizni zaxiralang. Imzo kaliti: updates/release-trust.pub." }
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
                    Label { text:win.snap.generated_at?"Oxirgi tekshiruv: "+String(win.snap.generated_at).slice(11,19)+" UTC":"Tizim holati olinmoqda"; color:win.muted; font.pixelSize:11 }
                }
            }
        }
    }
    Dialog {
        id:jobDialog
        title:"Ish tafsilotlari"; modal:true; width:Math.min(540,win.width-60)
        anchors.centerIn:parent
        standardButtons:Dialog.Close
        ColumnLayout {
            width:parent.width; spacing:10
            Eyebrow { text:"ISH ID" }
            Body { text:win.chosenJob?win.chosenJob.id:"—" }
            StateChip { code:win.chosenJob?win.chosenJob.state:"" }
            Body { text:win.chosenJob?win.value(win.chosenJob.detail):"—" }
            Caption { text:"Yaratilgan: "+(win.chosenJob?win.value(win.chosenJob.created):"—") }
            Caption { text:"Texnik yozuvlar ish papkasida saqlanadi. Ish tugagani bashorat sifatini kafolatlamaydi." }
            RowLayout {
                StudioButton { text:"ID nusxalash"; enabled:!!win.chosenJob; onClicked:studio.copy_text(win.chosenJob.id) }
                StudioButton { text:"Ish papkasini ochish"; enabled:!!win.chosenJob && win.chosenJob.state!=="queued"; onClicked:studio.open_job(win.chosenJob.id) }
            }
        }
    }
}
