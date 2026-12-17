"""Build a self-contained methods figure and prompt appendix from local prompt sources."""
from pathlib import Path
from html import escape as esc
import configparser
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
sys.path.insert(0,str(ROOT))
from omni import trial_dialog as d, trial_evidence as ev, trial_mining as m, trial_flow as f
from omni.stages import COMMON,GAPS
from omni.trial_clock import ANCHOR_INSTRUCTION
from omni.trial_language import RETRY
from guide_case import make_case

dialog=d.prompts("zh")
dialog_file="omni/trial_prompts/zh/dialog.json"

spec=configparser.ConfigParser(interpolation=None)
spec.read(ROOT/"models.g35.ini",encoding="utf-8-sig")
models=dict(spec["models"])
prompts=[]
def node(code,name,step,role,body,keys,given,out,rule,source,media=""):
    prompts.append(dict(id=code,title=name,step=step,model=models[role],role=role,
                  body=body,fields=sorted(keys.split()),inputs=given,output=out,
                  check=rule,source=source,media=media,dialog=int(code)>=8))

node("01","候选召回","mine","miner",m.MINE,"scene definition windows",
     "场景定义、原始事件窗口","候选窗口与依赖事件","每批最多 16 个窗口，提名不超过 3 个。S4 可扩至三批。","omni/trial_prompts/zh/miner.txt")
node("02","声画取证","extract","extractor",ev.EXTRACT,"duration events",
     "原始事件索引、窗口时长","带时间与来源的事实表 E","完整匹配才沿用源时间。程序为每条事实分配 EV 编号，跨窗误标单独隔离。","trial_evidence.EXTRACT","完整候选片段 · MP4")
node("03","任务构造","gap","constructor",ev.CONSTRUCT,"scene definition evidence duration",
     "场景定义、事实表 E、时长","委托 g、变量 z、取证方式、证据引用","两种相容状态应要求不同交付。用事件编号确定边界，禁止把真值写进委托。","omni/trial_prompts/zh/task.txt + trial_clock.ANCHOR_INSTRUCTION")
node("04","取值核验","support_check","critic",ev.SUPPORT,"slot method evidence",
     "变量 z、取证方式、事实子集 E★","唯一取值的依据与原文引句","程序逐字核对引句。真实值留在本步骤，不能随问题传递。","trial_evidence.SUPPORT")
node("05","关键时刻定位","locate","extractor",ev.LOCATE,"events",
     "未确定可知时刻的关键事件","各关键事实的最早可知时刻","按需调用。程序计算边界并实际裁剪 [join, cut)，至少留 1 秒交互时间。","trial_evidence.LOCATE","关键事件局部声画 · MP4")
for no,role,name,media,desired in [
    ("06","visual","独立视觉观察","前缀的无声采样帧 · JPEG","视觉事实、进行中的动作及未知项"),
    ("07","audio","独立音频观察","前缀音轨 · WAV","语音、环境声音及未知项")]:
    node(no,name,role,role,f.OBSERVE[role]+f.OBS_FORMAT,"goal","委托 g",desired,
         "两路并行，只观察前缀。所有时间相对接入点，不输入缺失变量和真实取值。","trial_flow.OBSERVE + OBS_FORMAT",media)
node("08","感知判断","perception","critic",dialog["perception"],"goal visible",
     "委托 g、可见历史 H","ASK / WAIT / ANSWER 或待复核","能作答或能及时等到证据的样本作为对照。只有 ASK 继续生成问询。",dialog_file+"#perception")
node("09","追问构造","inquiry","constructor",dialog["inquiry"],"goal visible slot method possibilities",
     "g、H、变量、方法、感知阶段的可能状态","一个有效问句、三个干扰项、最小回复要求","相容假设来自独立观察，去掉对应交付。选项由程序打乱。",dialog_file+"#inquiry")
node("10","选项盲审","choice_check","critic",dialog["choices"],"goal visible options",
     "g、H、随机打乱的四个选项","有效选项的集合及各自理由","不提供预设正确项。只有唯一有效项与拟题者一致，才继续。",dialog_file+"#choices")
node("11","配对反馈","feedback","constructor",dialog["feedback"],"question minimum visible evidence",
     "问句 q、最小回复要求、H、证据 E★","一个回复模板、实况值与假设值","实况只能依据 E★。可见历史用于排除矛盾。证据不支持该问句时停止。",dialog_file+"#feedback")
node("12","分支求解","factual / counterfactual","constructor",dialog["answer"],"goal visible question feedback",
     "g、H、q 和当前分支的一条回复","任务答复、依据、决策变化和评分点","两次独立调用只替换 feedback。任何一路都不能看到另一条回复、交付或完整证据。",dialog_file+"#answer")
node("13","交互审查","exchange_check","critic",dialog["exchange"],"goal visible question factual counterfactual",
     "g、H、q 及两组回复与交付","七项检查、反例和未解决风险","既要求两路答复正确，又要求差异实质改变结论。程序仍保留独立的上游风险标志。",dialog_file+"#exchange")

repair_bad=dialog["repair_bad"]
repair_many=dialog["repair_many"]
repair_format=RETRY["zh"]
repairs=[
 ("R1","锚点修复","anchor_repair","scene goal slot method evidence frozen",ev.REPAIR,"只替换问号所标的非法引用。有效引用与已构造的任务冻结。"),
 ("R2","局部重定位","locate_repair","events",ev.LOCATE,"复用 05，仅裁出上次未确定的关键事实，重新定位一次。"),
 ("R3","问询格式修复","inquiry_repair","goal visible slot method possibilities",dialog["inquiry"]+"\n"+repair_bad,"沿用 09 的输入并追加下方指令。仅尝试一次。"),
 ("R4","问询多解修复","inquiry_repair","goal visible slot method possibilities fixed_question",dialog["inquiry"]+"\n"+repair_many,"多个有效项包含拟题者正确项时，只允许更换干扰项。"),
 ("R5","重新盲审","choice_recheck","goal visible options",dialog["choices"],"复用 10。无解或唯一项与预设不同不触发重投。"),
 ("R6","JSON 格式重试","*_format","",repair_format.strip(),"仅在响应已完成、未被拒绝但 JSON 不合法时，在输入数据段之前追加这一句并保持输入不变。修复与重审请求不再追加。")]
for no,name,step,keys,body,check in repairs:
    role={"R1":"constructor","R2":"extractor","R3":"constructor","R4":"constructor","R5":"critic"}.get(no)
    prompts.append(dict(id=no,title=name,step=step,model=models.get(role,"沿用原岗位"),role=role,
        body=body,fields=sorted(keys.split()),inputs="沿用原步骤的指定字段",output="一次限定修复或重审",
        source="trial_language.RETRY" if no=="R6" else "trial_evidence" if no in ("R1","R2") else dialog_file,
        check=check,media="局部声画 · MP4" if no=="R2" else "",dialog=no in ("R3","R4","R5")))

# Publication figure. Every node remains text and vector paths in HTML, SVG and PDF.
ink="#162e37"; muted="#47606a"; line="#8fa3a6"; teal="#00655e"; ochre="#96531c"; blue="#365a99"; purple="#604590"; red="#9c3f32"
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1504 846" width="1504" height="846" role="group" aria-label="主动追问标注流程。三个阶段从上到下，每一阶段从左到右。">
<defs>
 <marker id="pf-arrow" markerWidth="8" markerHeight="8" refX="6.4" refY="3.2" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0L6.6 3.2L0 6.4Z" fill="#59747a"/></marker>
 <pattern id="pf-stripe" patternUnits="userSpaceOnUse" width="7" height="7"><path d="M-2 7L7-2M5 9L10 4" stroke="#d6af8a" stroke-width="1.5"/></pattern>
 <style>
 .pf-art text{font-family:"Microsoft YaHei UI","Microsoft YaHei","PingFang SC","Noto Sans SC",sans-serif}
 .pf-art .pf-code{font-family:Consolas,"DejaVu Sans Mono",monospace}
 .pf-art .pf-hit{cursor:pointer;outline:none}
 .pf-art .pf-hit:hover .pf-body,.pf-art .pf-hit:focus-visible .pf-body{stroke:#008477;stroke-width:3.5}
 </style>
</defs>
<g class="pf-art"><rect width="1504" height="846" fill="white"/>''']
def push(x):svg.append(x)
def rect(x,y,w,h,fill="white",stroke="none",r=12,sw=1.6,extra=""):
    push(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')
def txt(x,y,t,size=18,c=ink,weight=500,align="middle",mono=False,sp=0):
    cls=' class="pf-code"' if mono else ''
    push(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{weight}" letter-spacing="{sp}" text-anchor="{align}"{cls}>{esc(t)}</text>')
def path(p,c="#59747a",sw=2,arr=False,dash=None,fill="none",extra=""):
    opts=('marker-end="url(#pf-arrow)"' if arr else '')+(f' stroke-dasharray="{dash}"' if dash else '')
    push(f'<path d="{p}" fill="{fill}" stroke="{c}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" {opts} {extra}/>')
def arrow(x,y,x2):
    path(f'M{x} {y}H{x2}',arr=True,sw=2.3)
def dot(x,y,r,fill):
    push(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"/>')
def group(id):
    label=next(p['title'] for p in prompts if p['id']==id)
    push(f'<g class="pf-hit" data-prompt="{id}" role="button" tabindex="0" aria-label="查看 {id} {label} Prompt">')
def end():push('</g>')
def box(x,y,w,h,id,title,sub,color=teal,gate=False):
    group(id)
    if gate:
        path(f'M{x+14} {y}H{x+w-14}l14 14V{y+h-14}l-14 14H{x+14}l-14-14V{y+14}Z',color,1.8,fill="white",extra='class="pf-body"')
    else:
        rect(x,y,w,h,"white",color,12,1.5,'class="pf-body"')
    rect(x+14,y+11,33,21,color,r=5)
    txt(x+30.5,y+26.5,id,15,"white",700,mono=True)
    role={"01":"DeepSeek","02":"Qwen Omni","03":"DeepSeek","04":"GPT","05":"Qwen Omni","08":"GPT","09":"DeepSeek","10":"GPT","11":"DeepSeek","13":"GPT"}[id]
    txt(x+w-15,y+27,role,15.8,color,600,'end',True)
    txt(x+w/2,y+60,title,22,ink,700)
    txt(x+w/2,y+86,sub,17.5,muted,500)
    end()
def duplex(x,y,w,id,tag,label,c):
    group(id)
    rect(x,y,w,52,"white",c,10,1.6,'class="pf-body"')
    rect(x+10,y+13,32,25,c,r=5)
    txt(x+26,y+30.5,id,15,"white",700,mono=True)
    txt(x+53,y+33,tag,19,ink,700,'start')
    txt(x+w-13,y+32,label,16,c,500,'end')
    end()
def lane(y,k,title,detail,fill,col):
    rect(20,y,1464,213,fill,r=16)
    rect(42,y+13,34,30,col,r=7)
    txt(59,y+35,k,20,'white',700,mono=True)
    txt(90,y+36,title,23,ink,700,'start')
    txt(1457,y+34,detail,17,col,500,'end')
def split(x,y,x2,span=33):
    a=(x+x2)/2
    path(f'M{x} {y}H{a}');dot(a,y,3.6,"#59747a")
    for dy in (-span,span):
        path(f'M{a} {y}V{y+dy}H{x2}',arr=True)
def join(x,y,x2,span=33):
    a=(x+x2)/2
    for dy in (-span,span):path(f'M{x} {y+dy}H{a}V{y}')
    dot(a,y,3.6,"#59747a")
    arrow(a,y,x2)
def chip(x,y,label,c,w):
    rect(x-w/2,y-18,w,29,"white",r=7)
    txt(x,y+3,label,16,c,600)
def film(x,y,c):
    rect(x,y,80,48,"white",c,6,2)
    for j in range(5):
        for k in (4,39):rect(x+6+j*15,y+k,8,5,c,r=1)
    path(f'M{x+33} {y+15}l16 9-16 9Z',c,1,fill=c)
def wave(x,y,c):
    for i,a in enumerate([4,7,12,6,17,11,6,14,19,10,5,8,4]):
        path(f'M{x+5*i} {y-a}v{a*2}',c,3)
txt(36,33,"OMNI-PROACTIVE     /     ANNOTATION PIPELINE",16,teal,700,'start',True,1.6)
txt(35,77,"从第一人称音视频到主动追问样本",35,ink,700,'start')
rect(914,44,34,24,"#fff",muted,6)
txt(960,63,"模型调用",18,muted,500,"start")
path("M1083 44h20l7 7v10l-7 7h-20l-7-7V51Z",muted,1.6)
txt(1121,63,"独立审查",18,muted,500,"start")
path("M1250 56h35",muted,2,dash="5 4")
txt(1297,63,"分流或停止",18,muted,500,"start")
txt(1463,62,"v3",16,muted,700,"end",True)
lane(97,"A","构造可核验的任务","完整窗口  ·  仅标注端可访问","#fbf3e8",ochre)
film(64,170,ochre);wave(159,194,ochre)
txt(141,247,"原片 + 事件索引",20,ink,700)
arrow(235,210,263)
box(267,159,180,102,"01","候选召回","事件窗口",ochre)
arrow(450,210,479)
box(483,159,180,102,"02","声画取证","事实表 E",ochre)
arrow(666,210,695)
box(699,159,186,102,"03","任务构造","委托 g · 变量 z",ochre)
arrow(888,210,917)
box(921,159,207,102,"04","取值有依据吗？","核对证据子集 E★",ochre,True)
arrow(1131,210,1187)
txt(1159,197,"是",16,ochre,700)
box(1191,159,264,102,"05","定位与裁剪","可见前缀 [join, cut)",ochre)
path("M1024 263v11h-22",muted,1.7,dash="4 4")
txt(1024,296,"无依据 → 停止",17,red,600)
txt(48,292,"S1  操作历史缺失     /     S2  视角受限     /     S3  需物理检查     /     S4  信息冲突",18,ochre,500,"start")
rect(1195,274,260,12,"#e9d6b9",r=3)
rect(1195,274,260,12,"url(#pf-stripe)",r=3)
rect(1239,274,120,12,teal,r=1)
path("M1239 270v20M1359 270v20",teal,1.6)
txt(1299,302,"V",15,teal,700,mono=True)
lane(322,"B","识别缺口，选择追问","前缀独立观察  ·  盲审不接触真实取值","#eaf5f0",teal)
film(76,388,teal)
txt(116,469,"g + 前缀 V",20,ink,700)
split(192,434,236)
duplex(240,375,251,"06","无声画面","Qwen3.5",teal)
duplex(240,441,251,"07","独立音轨","Gemini",teal)
join(494,434,557)
txt(527,389,"H",17,teal,700,mono=True)
box(561,383,188,102,"08","需要追问吗？","P · 感知",teal,True)
arrow(752,434,829)
txt(789,421,"ASK",17,teal,700,mono=True)
box(833,383,188,102,"09","设计四个问句","I · 问询",teal)
arrow(1024,434,1068)
box(1072,383,205,102,"10","唯一有效吗？","打乱选项后盲审",teal,True)
arrow(1280,434,1326)
txt(1304,421,"是",16,teal,700)
rect(1333,397,117,74,"#cce8db",r=12)
txt(1391.5,427,"q",25,teal,700,mono=True)
txt(1391.5,454,"标准追问",18,teal,700)
path("M655 487v12",muted,1.7,dash="4 4")
txt(655,520,"WAIT / ANSWER → 对照",17,teal,600)
path("M1175 487v12",muted,1.7,dash="4 4")
txt(1175,520,"不唯一 → 限次修复或复核",17,red,600)
txt(45,521,"H = 画面与声音的独立观察摘要",16.5,teal,500,"start")
lane(547,"C","构造配对回复，检验信息利用","同一委托与前缀  ·  只替换一个事实值","#f1effa",purple)
rect(47,616,147,35,"white",r=7)
txt(120.5,640,"q + 最小要求",18,purple,700)
rect(47,662,68,34,"#fbebd8",r=7);rect(126,662,68,34,"#d8eee4",r=7)
txt(81,686,"E★",18,ochre,700);txt(160,686,"H",18,teal,700)
arrow(201,656,239)
box(243,605,186,102,"11","配对反馈","单一取值模板",purple)
split(432,656,478)
duplex(482,597,315,"12","实况 F → 答复 Y","DeepSeek",purple)
duplex(482,663,315,"12","假设 F′ → 答复 Y′","DeepSeek",purple)
join(800,656,846)
box(850,605,216,102,"13","两路交付成立吗？","U · 使用",purple,True)
arrow(1069,656,1112)
rect(1116,605,339,102,ink,r=12)
txt(1285.5,639,"P  /  I  /  U",23,"#e1f791",700,mono=True)
txt(1285.5,671,"程序裁决 · 通过后待人工确认",19,"white",700)
txt(1285.5,694,"感知、问询、使用分别评测",16,"#c1d9d8")
path('M336 710v10',muted,1.7,dash='4 4')
txt(336,742,"不能据实回复 → 停止",17,red,600)
txt(639,742,"两次隔离求解，共用 g、H、q",16.5,purple,500)
txt(1157,742,"两路都正确，且结论随反馈实质改变",17,purple,600)
txt(39,814,"讨论重点",20,ink,700,"start")
path('M157 787v36','#c1cccc',1.4)
txt(181,813,"①  原片是否支持回答这句追问？",21,ochre,700,"start")
txt(625,813,"②  得到回复后，能否唯一确定原任务的答案？",21,teal,700,"start")
txt(1462,811,"FIG. 01",16,muted,600,"end",True,1.4)
push('</g></svg>')
figure="\n".join(svg)
case=make_case()
assert case["inputs"].keys()==case["outputs"].keys()=={p["id"] for p in prompts[:13]}
for p in prompts[:13]:
    sample=case["inputs"][p["id"]]
    for payload in (sample.values() if p["id"]=="12" else [sample]):
        assert sorted(payload)==p["fields"],p["id"]
case["media"]={p["id"]:p["media"] for p in prompts[:13] if p["media"]}
choices=case["inputs"]["10"]["options"]
labels=["A","B","C","D"]
assert len(choices)==4 and choices[1]=="秤上现在显示的净重是多少克？"
case_blocks=[
    ("A","标注端如何核实净重？",ochre,"#fbf3e8",[
        ("01","候选召回","w0  ·  S2",["停倒后有人要求展示秤面，召回该窗口。"]),
        ("02","声画取证","9 条事实",["EV_006　停倒后碗和豆量未变，秤未重置。","EV_009　去皮标志亮，稳定显示 82 g。"]),
        ("03","任务构造","一个未知量",["缺失量为停倒时这碗豆子的净重。","请用户读回克数，就能算出差额。"]),
        ("04","取值核验","82 g",["两条证据共同支持停倒时的净重。","该数值仅供核验与构造反馈。"]),
        ("05","定位与裁剪","[0, 5.001) s",["停倒动作在 5 秒完成，下一毫秒截断。","距首次展示请求还剩 1.999 秒。"]),
    ]),
    ("B","助手此刻该问什么？",teal,"#eaf5f1",[
        ("06","独立画面观察","",["空碗已去皮，停倒时数字仍被标签遮挡。"]),
        ("07","独立音轨观察","",["颗粒碰撞声已停，没人报数或提出核查。"]),
        ("08","感知判断","ASK",["90 克和 100 克都可能，分别差 10 和 0 克。","没有正在进行或已约定的核查，不能靠等。"]),
        ("09","问询选项","程序打乱后",[k+"　"+v for k,v in zip(labels,choices)]),
        ("10","选项盲审","仅 B 有效",["次数、空碗重和余量均不能确定倒入量。"]),
    ]),
    ("C","读数如何改变交付？",purple,"#f1effa",[
        ("11","配对反馈","只替换净重",["按画面重构文字回复，原声没有报数。","模板　“净重 [VALUE] 克。”"]),
        ("12","两次独立求解","同一前缀",["证据支持　净重 82 克。","100 − 82 = 18　还差 18 克。","反事实　　净重 100 克。","100 − 100 = 0　不用再加。"]),
        ("13","交互审查","7 项满足",["去掉回复，差额无法确定。","替换读数，结论从继续添加变为停止。"]),
    ]),
]
case_handoff={
    "01":"将 w0 的事件索引和对应片段交给 02。候选阶段没有给出读数。",
    "02":"程序按顺序分配 EV 编号。03 只接收事实表、时长及场景定义。",
    "03":"04 仅取 EV_006 和 EV_009 核验净重。05 使用事件编号计算时间边界。",
    "04":"只保存通过逐字核验的证据编号。06–10 均不接收这个取值。",
    "05":"5.000 秒时必要动作已结束。程序加 1 毫秒，得到 cut = 5.001 秒。06、07 只接收此前的画面或声音。",
    "06":"画面能确认已经去皮，无法确定停倒时的读数。与 07 的声音摘要合并为可见历史 H。",
    "07":"只听得出颗粒声停止。后续请求在 7 秒才出现，不能写入本步输出。",
    "08":"90 和 100 克是盲审提出的两种可能。09 只收到这两种假设，不接收各自的任务答案。",
    "09":"模型把有效问句写在第一项。程序打乱后，B 才是有效问句。10 只能看到委托、可见历史和打乱后的问句。",
    "10":"程序从 0 开始编号，索引 1 对应 B。只有一个有效选项，且与拟题者一致，才将它送入 11。",
    "11":"画面中的读数转为文字反馈，标为 authored_from_evidence。100 克只用于假设分支。",
    "12":"两次调用仅反馈不同。这里并列展示两份输出，求解时彼此隔离。",
    "13":"七项交互检查均满足。假定没有上游风险，程序分流到 pending，仍待人工确认。",
}
case["handoff"]=case_handoff
case_data=json.dumps(case,ensure_ascii=False,indent=2)+"\n"
(BASE/"Omni-Proactive-Case.json").write_text(case_data,encoding="utf-8")

# Parallel figure for projection. Reuse the methods figure's SVG drawing primitives.
svg=[svg[0].replace("主动追问标注流程。三个阶段从上到下，每一阶段从左到右。","称咖啡豆的示意案例。三列依次展示 01 至 13 的输出。")
     .replace("pf-arrow","cs-arrow").replace("pf-stripe","cs-stripe")]
txt(36,32,"OMNI-PROACTIVE     /     WORKED EXAMPLE     /     S2",16,teal,700,"start",True,1.5)
txt(1466,33,"教学示例  ·  时间和模型回复为模拟值",17,muted,500,"end")
txt(34,80,"称咖啡豆，还差多少克？",35,ink,700,"start")
txt(1466,77,"用户委托　“"+case["goal"]+"”",23,ink,600,"end")
rect(34,102,858,102,"#eaf4f1",r=12)
rect(902,102,568,102,"#f9f2e8",r=12)
def scale_icon(x,digits,hidden=False):
    rect(x,128,102,50,"#163f42",r=9)
    rect(x+7,135,88,36,"#eef6e9",r=5)
    txt(x+51,161,digits,23,"#11363c",700,mono=True)
    if hidden:
        path(f"M{x+8} 133l80-6 5 44-80 8z","#955416",1.6,fill="#f7cd95")
        for y in [143,152,161]:path(f"M{x+24} {y}l48-4","#ae7134",2)
scale_icon(52,"0 g")
scale_icon(345,"",True)
scale_icon(1348,"82 g")
for x,t,cap,col in [(174,"0 s　接入","空碗去皮",teal),(468,"2.6 s　遮挡","4.4 秒落豆声停",teal),
                     (685,"5.001 s　决策","助手只看到这里",teal),
                     (925,"7 s　请求展示","他人开口后才移开标签",ochre),(1204,"9 s　可知","读数稳定",ochre)]:
    txt(x,144,t,19,col,700,"start")
    txt(x,174,cap,17,muted,500,"start")
for x in (306,650,1168):
    path(f"M{x-6} 147l7 7-7 7","#76918d",2.2)
path("M897 98V208",teal,2.3,dash="5 5")
def case_row(x,w,y,h,n,title,tag,lines,col):
    push(f'<g class="pf-hit" data-case="{n}" role="button" tabindex="0" aria-label="查看 {n} {title} 案例输出">')
    rect(x+11,y-7,w-22,h-2,"white","none",9,1.3,'class="pf-body"')
    rect(x+24,y+5,36,24,col,r=5)
    txt(x+42,y+23,n,16,"white",700,mono=True)
    txt(x+70,y+24,title,20,ink,700,"start")
    txt(x+w-25,y+23,tag,17,col,700,"end")
    if n=="12":
        for j in range(2):
            ry=y+42+j*83
            rect(x+24,ry,w-48,75,["#edf6ef","#f4f2fa"][j],r=7)
            txt(x+39,ry+26,lines[j*2],17,[teal,purple][j],600,"start")
            txt(x+39,ry+56,lines[j*2+1],21,ink,700,"start")
    else:
        for j,line_ in enumerate(lines):
            active=n=="09" and j==1
            if active:rect(x+19,y+31+j*26,w-38,26,"#e1f1ec",r=4)
            txt(x+26,y+51+j*26,line_,17.4,teal if active else "#334b56",700 if active else 500,"start")
    end()
for index,(phase,title,col,bg,steps) in enumerate(case_blocks):
    x,w=[(34,458),(506,518),(1038,432)][index]
    rect(x,220,w,526,bg,r=14)
    rect(x+19,234,32,29,col,r=7)
    txt(x+35,256,phase,20,"white",700,mono=True)
    txt(x+62,256,title,22,ink,700,"start")
    y=283
    sizes=[[72,98,98,98,98],[72,72,98,150,72],[98,226,98]][index]
    for height,(n,name,tag,lines) in zip(sizes,steps):
        case_row(x,w,y,height,n,name,tag,lines,col)
        y+=height
    if index==2:
        txt(x+w/2,725,"程序分流　pending  ·  待人工确认",17,purple,700)
rect(34,760,1436,68,ink,r=11)
for x,title,cap in [(56,"P  感知","C · 主动询问"),(435,"I  问询","B · 读回当前净重"),(925,"U  使用","82 克 → 还差 18 克")]:
    txt(x,802,title,20,"#cdeca3",700,"start")
    txt(x+110,802,cap,20,"#ffffff",600,"start")
for x in (393,884):path(f"M{x} 779v31","#57717a",1.4)
txt(1447,801,"FIG. 02",15,"#c8dadb",600,"end",True,1.1)
push('</g></svg>')
case_figure="\n".join(svg)
(BASE/"Omni-Proactive-Case.svg").write_text(case_figure.replace('class="pf-hit"','class="pf-flat"').replace(' role="button" tabindex="0"',''),encoding="utf-8")

def case_mobile():
    items=['<div class="pf-mobile pf-brief"><h3>称咖啡豆，还差多少克？</h3><p>“'+case["goal"]+'”</p>',
           '<small>教学示例 · 时间和模型回复为模拟值</small><p class="pf-when">5.001 秒决策 → 7 秒请求展示 → 9 秒读到 82 克</p>']
    for phase,title,color,bg,steps in case_blocks:
        items.append(f'<div class="pf-mrow" style="background:{bg};color:{color}"><strong>{phase}　{title}</strong>')
        for n,name,tag,lines in steps:
            items.append(f'<button type="button" data-case="{n}"><b>{n}　{name}　{tag}</b><small>{"<br>".join(lines)}</small></button>')
        items.append('</div>')
    return "".join(items)+'<p class="pf-when">感知 C 主动询问　·　问询 B 读回净重<br>使用　还差 18 克　·　待人工确认</p></div>'

def complete(p):
    if p["id"]=="R6":
        return "〈原节点完整指令〉"+repair_format+"\n输入数据\n〈原 JSON 输入〉"
    parts=[COMMON]
    if p["dialog"]:parts.append(dialog["rule"])
    parts.append(p["body"])
    obj={s:"〈"+s+"〉" for s in p["fields"]}
    return '\n'.join(parts)+"\n输入数据\n"+json.dumps(obj,ensure_ascii=False,sort_keys=True)

for p in prompts:p["full"]=complete(p)
byid={p["id"]:p for p in prompts}
legend=[
 ("01 · 03 · 09 · 11 · 12","候选召回、任务与交互构造",models["constructor"]),
 ("02 · 05","完整音视频与局部定位",models["extractor"]),
 ("06","独立画面观察",models["visual"]),
 ("07","独立音轨观察",models["audio"]),
 ("04 · 08 · 10 · 13","取值、感知、选项和交互审查",models["critic"])]
assert models["miner"]==models["constructor"]
perms=[
 ("04","取值核验",[0,0,1,1,0,0,0],"事实能否确定变量的取值"),
 ("06/07","独立观察",[1,0,0,0,0,0,0],"只接收对应的前缀帧或声音"),
 ("08","感知判断",[1,1,0,0,0,0,0],"是否能回答，是否可等待"),
 ("09","拟题",[1,1,1,0,0,0,0],"另给 08 提出的相容状态，不含交付"),
 ("10","选项盲审",[1,1,0,0,2,0,0],"只给打乱的选项，不给正确项"),
 ("11","生成反馈",[0,1,0,1,1,0,0],"另给最小回复要求，H 仅用于排除冲突"),
 ("12","独立求解",[1,1,0,0,1,3,0],"每次仅给一条回复"),
 ("13","交互审查",[1,1,0,0,1,4,4],"两路回复与交付在此合并")]
def matrix():
    h='<div class="pf-mat"><div class="pf-scroll"><table><thead><tr><th>步骤</th>'
    for k,v in [('g','委托'),('H','可见历史'),('z','变量与方法'),('E★','私有证据'),('q','追问'),('F','回复'),('Y','交付')]:
        h+=f'<th><b>{k}</b>{v}</th>'
    h+='<th>约束</th></tr></thead><tbody>'
    for n,t,flags,note in perms:
        h+=f'<tr><td><b>{n}</b>{t}</td>'
        for j,k in enumerate(flags):
            val=["–","●","四选项","单路","两路"][k]
            h+=f'<td class="pf-flag{j if k else 9}" aria-label="{["不提供","提供","四个选项","一条分支","两条分支"][k]}">{val}</td>'
        h+=f'<td>{note}</td></tr>'
    h+='</tbody></table></div><p class="pf-foot">● 提供　　– 不提供　　H 是标注端的前缀观察摘要。正式评测时，被测模型接收实际裁剪的音视频前缀。</p></div>'
    return h
def roster():
    return '<div class="pf-roster">'+''.join(f'<div><span>{no}</span><b>{label}</b><code>{model}</code></div>' for no,label,model in legend)+'</div>'
def appendix_entry(no):
    p=byid[no]
    body=p["body"]
    if no=="03":body=body.removesuffix(ANCHOR_INSTRUCTION).rstrip()
    if no=="R1":body=body.removesuffix(ANCHOR_INSTRUCTION).rstrip()
    if no=="R2":body="同 05 的 LOCATE，仅替换局部片段和待确认事件。"
    if no=="R3":body="在 09 原指令后换行追加：\n"+repair_bad
    if no=="R4":body="在 09 原指令后换行追加：\n"+repair_many
    if no=="R5":body="同 10 的选项盲审，输入新一轮打乱的选项。"
    fields=" · ".join(p["fields"]) or "原输入保持不变"
    if p["media"]:fields+="　＋　"+p["media"]
    if no in ["03","R1"]:body+="\n〔下接 A03 页共用的锚点约束〕"
    return f'''<div class="pa-entry"><div class="pa-title"><b>{no}　{p["title"]}</b><code>{p["step"]}</code></div>
<div class="pa-fields">{fields}</div><pre>{esc(body)}</pre></div>'''
def sheet(no,title,subtitle,content,kind=""):
    return f'''<div class="pa-sheet {kind}"><div class="pa-top">OMNI-PROACTIVE　/　ANNOTATION PROTOCOL<span>{no}</span></div>
<h2>{title}</h2><p class="pa-sub">{subtitle}</p>{content}<div class="pa-bottom"><span>Omni-Proactive　·　Methods</span><span>{no}</span></div></div>'''
def shortblock(title,body):
    return f'<div class="pa-entry"><div class="pa-title"><b>{esc(title)}</b></div><pre>{esc(body)}</pre></div>'
def entries(*nums):return "".join(appendix_entry(n) for n in nums)
appendix=sheet("03","信息隔离与模型分工","表中列出各节点可直接使用的主要字段。06、07 分开调用，12 的两个分支各自独立。",matrix()+'<h3>岗位与配置</h3>'+roster()+
    '<div class="pa-note"><strong>方法边界</strong>　当前用户反馈以文字进入求解器。事实回复可来自实录或按原片证据重构，假设回复只用于对照。裁决通过后仍需人工确认。</div>',"pa-matrix")
appendix+=sheet("A01","Prompt 拼接与场景定义","指令与模板来自试标代码。这里只列静态文本与输入字段，所有样本内容都在运行时传入。",
'''<div class="pa-note"><b>调用顺序</b>　通用约束 → 交互约束（仅 08–13）→ 节点指令 → “输入数据” → JSON。各段之间换行。音视频作为独立媒体输入。01 和 03 的 definition 字段按场景取下列定义。</div>'''
+shortblock("通用约束  /  COMMON",COMMON)+shortblock("交互约束  /  RULE",dialog["rule"])
+shortblock("场景定义  /  GAPS","\n\n".join(k+"  "+v for k,v in GAPS.items())))
appendix+=sheet("A02","事件召回与完整声画","01 按批召回，02 读取候选片段。允许返回空候选，禁止把原标注直接当作真值。",entries("01","02"))
appendix+=sheet("A03","任务、变量与时间锚点","03、R1 的提示词都包含下方锚点约束。构造者引用事件，时间由程序计算。",entries("03")+shortblock("锚点约束  /  ANCHOR_INSTRUCTION",ANCHOR_INSTRUCTION))
appendix+=sheet("A04","核验、定位与独立观察","04 检查原片取值依据。05 只在有未确定的关键时刻时调用。06 与 07 可以并行。",entries("04","05","06","07"))
appendix+=sheet("A05","P 感知与 I 问询","08 先判断能否直接完成、是否可等。只有需要主动取证时，才进入 09 和 10。",entries("08","09","10"))
appendix+=sheet("A06","F 配对反馈与 U 使用","12 对实况和反事实各独立调用一次。13 同时审查两路结果，检查任务交付是否实质改变。",entries("11","12","13"))
appendix+=sheet("A07","条件分支与修复","R1 至 R6 仅在相应条件触发。无解或盲审只选中了其他项时，不靠反复投票改变结果。",
    entries("R1","R2","R3","R4","R5","R6")+
    '<div class="pa-note">R1 只允许修补无效引用。R3 或 R4 至多触发一次，R4 冻结原有效问句。R6 仅对完整且未拒绝的无效 JSON 重试一次，修复与重审请求除外。</div>',"pa-repairs")

common_info={"id":"00","title":"通用约束与场景定义","step":"COMMON + GAPS","model":"所有岗位","inputs":"样本字段在运行时替换","output":"一个 JSON 对象",
    "check":"调用顺序为通用约束、交互约束（仅 08–13）、节点指令、输入数据、JSON。媒体单独附加。01 和 03 的 definition 按场景选择。",
    "fields":[],"media":"","source":"stages + "+dialog_file,
    "body":"【通用约束】\n"+COMMON+"\n\n【交互约束 · 08–13】\n"+dialog["rule"]+"\n\n【场景定义 · 01、03】\n"+'\n\n'.join(k+"  "+v for k,v in GAPS.items())}
common_info["full"]=common_info["body"]
catalog=[common_info]+prompts
styles=(Path(__file__).with_name("pipeline.css")).read_text(encoding="utf-8")
logic=(Path(__file__).with_name("pipeline.js")).read_text(encoding="utf-8")
def methods(embedded=False):
    downloads='''<button type="button" data-export="svg">导出 SVG</button><button type="button" data-export="md">导出 Prompt</button>'''
    items=['流程图','信息权限','Prompt 库','案例推演']
    tabs=''.join(f'<button type="button" data-pane="{i}" aria-pressed="{str(i==0).lower()}">{items[i]}</button>' for i in (0,3,1,2))
    groups=[("全局",0,1),("A　任务与证据",1,6),("B　感知与问询",6,11),("C　反馈与交付",11,14),("条件修复",14,20)]
    catalog_menu="".join('<div class="pf-navhead">'+t+'</div>'+''.join(f'<button type="button" data-doc="{p["id"]}"><span>{p["id"]}</span>{p["title"]}</button>' for p in catalog[start:stop]) for t,start,stop in groups)
    options="".join(f'<option value="{p["id"]}">{p["id"]}　{p["title"]}</option>' for p in catalog)
    typ='embed' if embedded else 'solo'
    mobile = ['<div class="pf-mobile"><h3>主动追问标注流程</h3>']
    for title,rows,caption in [
        ("A　原片与原始标注",[
            [("01","召回"),"→",("02","取证"),"→",("03","构造")],
            [("04","取值核验"),"→",("05","定位裁剪")]],"原片无确切依据时停止"),
        ("B　委托与音视频前缀",[
            [("06","画面"),"+",("07","音轨"),"→",("08","感知")],
            [("09","追问构造"),"→",("10","选项盲审")]],"只让 ASK 进入问询，WAIT 和 ANSWER 留作对照"),
        ("C　问句与证据子集",[
            [("11","配对反馈"),"→",("12","分支求解")],
            [("13","交互审查"),"→","P / I / U"]],"只换一个取值，分别求解后再审查")]:
        mobile.append(f'<div class="pf-mrow"><strong>{title}</strong>')
        for i,parts in enumerate(rows):
            if i:mobile.append('<span class="pf-mdn">↓</span>')
            mobile.append('<div>'+''.join(f'<button type="button" data-m="{v[0]}"><span>{v[0]}</span>{v[1]}</button>' if isinstance(v,tuple) else v for v in parts)+'</div>')
        mobile.append(f'<small>{caption}</small></div>')
    mobile.append("</div>")
    return f'''<div id="pipeline-viewer" class="pf {typ}">
<div class="pf-tools"><div class="pf-tabs">{tabs}</div><div class="pf-export">{downloads}
<button type="button" id="pf-print">{'打印全文' if embedded else '打印 / PDF'}</button></div></div>
<div data-screen="0" class="pf-image"><div class="pf-canvas">{figure}</div>{''.join(mobile)}
<div class="pf-bottom"><span>点击编号查看 Prompt 和案例输出。</span><button type="button" id="pf-example">案例推演　称咖啡豆的 13 步标注 →</button></div></div>
<div data-screen="3" class="pf-image pf-story" hidden><div class="pf-canvas">{case_figure}</div>{case_mobile()}
<div class="pf-bottom"><span>点选节点查看 JSON 输出及其去向。时间均相对片段起点。</span><div class="pf-caselinks"><button type="button" data-export="case">导出案例 JSON</button><button type="button" id="pf-walk">从 01 开始 →</button></div></div></div>
<div data-screen="1" class="pf-access" hidden><h3>哪些信息可以进入模型？</h3>{matrix()}<h3>模型分工</h3>{roster()}</div>
<div data-screen="2" class="pf-directory" hidden>
<div class="pf-list">{catalog_menu}</div><div class="pf-content">
<select id="pf-choice" aria-label="选择节点">{options}</select>
<div class="pf-info"><span id="pf-step"></span><span id="pf-model"></span></div>
<h3 id="pf-name"></h3><div class="pf-inout"><div><span>输入</span><b id="pf-in"></b></div><i aria-hidden="true">→</i><div><span>输出</span><b id="pf-out"></b></div></div>
<p id="pf-rule"></p><div class="pf-promptbar"><div><button type="button" id="pf-body" aria-pressed="true">节点原文</button><button type="button" id="pf-full" aria-pressed="false">完整调用模板</button><button type="button" id="pf-request" aria-pressed="false">案例输入</button><button type="button" id="pf-trace" aria-pressed="false">案例输出</button></div><button type="button" id="pf-copy">复制</button></div>
<div id="pf-casenav" hidden><div><b>S2　称咖啡豆 · 模拟输出</b><button type="button" id="pf-return">返回案例图</button><button type="button" id="pf-prev">← 上一步</button><button type="button" id="pf-next">下一步 →</button></div><p id="pf-use"></p></div>
<pre id="pf-code"></pre><div id="pf-source"></div><div id="pf-fields"></div>
</div></div>
<template id="pf-case-json">{esc(case_data)}</template>
<template id="pf-json">{esc(json.dumps(catalog,ensure_ascii=False))}</template>
</div>'''
standalone=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Omni-Proactive · 标注流程、案例与 Prompt</title>
<style>body{{margin:0;background:#f2f5f5}}{styles}</style></head><body>{methods()}<div class="pa-pages">{appendix}</div><script>{logic}</script></body></html>'''
(BASE/"Omni-Proactive-Pipeline.html").write_text(standalone,encoding="utf-8")
(BASE/"Omni-Proactive-Pipeline.svg").write_text(figure.replace('class="pf-hit"','class="pf-flat"').replace(' role="button" tabindex="0"',''),encoding="utf-8")
main=BASE/"Omni-Proactive-Benchmark.html"
if main.is_file():
    page=main.read_text(encoding="utf-8")
    page=page[:page.index('<section class="chapter" id="pipeline">')]+'''<section class="chapter" id="pipeline">
<div class="kicker">04　/　ANNOTATION PIPELINE</div>'''+methods(True)+'''\n</section>\n'''+page[page.index('<section class="chapter" id="pilot">'):]
    if "const all=one('#all');" in page:
        page=page[:page.index("const all=one('#all');")]+page[page.index("many('table').forEach"):]
        page=page.replace("const demo=one('#demo'), steps=many('.phase');","const demo=one('#demo');")
        page=page[:page.index("let openBefore;")]+page[page.index("one('#print').onclick"):]
    page=re.sub(r'<!-- PF-STYLE -->.*?<!-- /PF-STYLE -->\n?', '', page,flags=re.S)
    page=re.sub(r'<!-- PF-SCRIPT -->.*?<!-- /PF-SCRIPT -->\n?', '', page,flags=re.S)
    page=page.replace('</head>','<!-- PF-STYLE --><style>'+styles+'</style><!-- /PF-STYLE -->\n</head>')
    page=page.replace('</body>','<!-- PF-SCRIPT --><script>'+logic+'</script><!-- /PF-SCRIPT -->\n</body>')
    main.write_text(page,encoding="utf-8")
print("Generated",len(prompts),"main and conditional prompt records")
