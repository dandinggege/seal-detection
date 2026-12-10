#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为 seal-for-pdf 目录中的每一枚印章生成两份带大段正文的 PDF。

- 每张印章图片随机生成两份 PDF（<印章名>_1.pdf、<印章名>_2.pdf），印章随机加盖在某一页
- 正文随机取自：银行借款合同、劳动合同、房屋租赁合同、技术服务合同、保密协议、
  货物采购合同、声明、学术论文、技术研究报告、签收确认书等
- 每份 PDF 同时生成同名 JSON（印章所在页及 x/y/width/height）与印章所在页的同名 PNG
- 依赖：reportlab、pillow、numpy、pymupdf

用法：
    python3 generate_seal_pdfs.py
    python3 generate_seal_pdfs.py --limit 3 --seed 7
    python3 generate_seal_pdfs.py --seal-dir ./seal-for-pdf --out-dir ./generated_pdfs
"""

import argparse
import io
import json
import random
from pathlib import Path

import fitz  # PyMuPDF，用于把印章所在页渲染成 PNG
import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# 基本参数
# ---------------------------------------------------------------------------

PAGE_W, PAGE_H = A4
MARGIN_L = MARGIN_R = 64
MARGIN_T = 76
MARGIN_B = 60
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R

FONT = "STSong-Light"          # 内置中文 CID 字体，无需外部字体文件
pdfmetrics.registerFont(UnicodeCIDFont(FONT))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

STYLES = {
    "title": ParagraphStyle(
        "title", fontName=FONT, fontSize=19, leading=28,
        alignment=TA_CENTER, spaceAfter=4,
    ),
    "meta": ParagraphStyle(
        "meta", fontName=FONT, fontSize=9.5, leading=15,
        alignment=TA_CENTER, textColor=colors.HexColor("#444444"), spaceAfter=2,
    ),
    "h1": ParagraphStyle(
        "h1", fontName=FONT, fontSize=13, leading=21,
        spaceBefore=12, spaceAfter=5,
    ),
    "h2": ParagraphStyle(
        "h2", fontName=FONT, fontSize=11, leading=18,
        spaceBefore=9, spaceAfter=3,
    ),
    "body": ParagraphStyle(
        "body", fontName=FONT, fontSize=10.5, leading=18.5,
        firstLineIndent=21, alignment=TA_JUSTIFY, wordWrap="CJK", spaceAfter=2,
    ),
    "item": ParagraphStyle(
        "item", fontName=FONT, fontSize=10.5, leading=18.5,
        leftIndent=21, firstLineIndent=0, alignment=TA_JUSTIFY,
        wordWrap="CJK", spaceAfter=2,
    ),
    "cell": ParagraphStyle(
        "cell", fontName=FONT, fontSize=9.5, leading=14, wordWrap="CJK",
    ),
    "ref": ParagraphStyle(
        "ref", fontName=FONT, fontSize=9, leading=14.5,
        leftIndent=18, firstLineIndent=-18, wordWrap="CJK",
    ),
    "sig": ParagraphStyle(
        "sig", fontName=FONT, fontSize=10.5, leading=21, wordWrap="CJK",
    ),
}

# ---------------------------------------------------------------------------
# 随机素材
# ---------------------------------------------------------------------------

CITIES = ["北京", "上海", "深圳", "杭州", "广州", "南京", "成都", "武汉", "西安", "苏州", "天津", "重庆"]
DISTRICTS = ["海淀区", "朝阳区", "浦东新区", "南山区", "西湖区", "天河区", "鼓楼区", "武侯区", "雁塔区", "工业园区"]
ROADS = ["建国路", "科技园区路", "金融大街", "中山大道", "人民路", "创业大道", "望江路", "科技大道", "长江路", "滨河西路"]

SURNAMES = "赵钱孙李周吴郑王冯陈蒋沈韩杨朱秦许何吕施张孔曹严华金魏陶姜谢邹韩唐"
GIVEN = ["伟", "芳", "娜", "敏", "静", "丽", "强", "磊", "洋", "勇", "军", "杰",
         "娟", "涛", "明", "超", "霞", "平", "刚", "建华", "文斌", "宇", "浩然",
         "凯", "晨", "欣", "振华", "思远", "雅静", "志强"]

COMPANY_CORE = ["华夏", "恒泰", "中远", "瑞丰", "汇通", "金石", "鼎盛", "朗信", "嘉禾",
                "天成", "云启", "博远", "星辰", "时代", "新联", "东方", "联合", "宏图",
                "盛世", "中信", "兴业", "光大", "民生", "国泰", "安泰", "骏达", "聚源",
                "德胜", "银河", "启明"]
COMPANY_TYPE = ["科技有限公司", "信息技术有限公司", "数据服务有限公司", "实业集团有限公司",
                "国际贸易有限公司", "医药科技有限公司", "建设工程有限公司", "资产管理有限公司",
                "供应链管理有限公司", "智能制造有限公司"]

UNIVERSITIES = ["清华大学", "北京大学", "浙江大学", "上海交通大学", "华中科技大学",
                "西安电子科技大学", "东南大学", "哈尔滨工业大学", "中国科学技术大学", "北京航空航天大学"]
COLLEGES = ["计算机科学与技术学院", "自动化学院", "电子信息工程学院", "软件学院",
            "人工智能研究院", "材料科学与工程学院", "网络空间安全学院"]
JOURNALS = ["计算机学报", "自动化学报", "软件学报", "电子学报", "中国科学：信息科学",
            "通信学报", "计算机研究与发展", "模式识别与人工智能"]

CN_ORD = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
          "十一", "十二", "十三", "十四", "十五", "十六", "十七", "十八"]
CN_DIGITS = "〇一二三四五六七八九"
CN_NUM = "零壹贰叁肆伍陆柒捌玖"
CN_UNIT = ["", "拾", "佰", "仟"]


def rand_person(rng):
    return rng.choice(SURNAMES) + rng.choice(GIVEN)


def rand_company(rng):
    return rng.choice(CITIES) + rng.choice(COMPANY_CORE) + rng.choice(COMPANY_TYPE)


def rand_address(rng):
    return f"{rng.choice(CITIES)}市{rng.choice(DISTRICTS)}{rng.choice(ROADS)}{rng.randint(1, 399)}号"


def rand_phone(rng):
    return f"{rng.choice(['010', '021', '0755', '0571', '020'])}-{rng.randint(60000000, 89999999)}"


def rand_date(rng):
    return rng.randint(2018, 2025), rng.randint(1, 12), rng.randint(1, 28)


def date_cn(rng):
    y, m, d = rand_date(rng)
    return f"{y}年{m}月{d}日"


def date_cn_long(rng):
    y, m, d = rand_date(rng)
    conv = lambda n: "".join(CN_DIGITS[int(c)] for c in str(n))
    return f"{conv(y)}年{CN_ORD[m - 1]}月{CN_ORD[d - 1]}日"


def _four(num):
    s, zero = "", False
    for i, ch in enumerate(str(num).zfill(4)):
        d = int(ch)
        if d == 0:
            zero = True
            continue
        if zero and s:
            s += "零"
        s += CN_NUM[d] + CN_UNIT[3 - i]
        zero = False
    return s


def rmb_upper(amount):
    """整数金额转人民币大写。"""
    if amount <= 0:
        return "零元整"
    parts = []
    yi, rest = divmod(amount, 100000000)
    wan, yuan = divmod(rest, 10000)
    if yi:
        parts.append(_four(yi) + "亿")
    if wan:
        if yi and wan < 1000:
            parts.append("零")
        parts.append(_four(wan) + "万")
    if yuan:
        if (yi or wan) and yuan < 1000:
            parts.append("零")
        parts.append(_four(yuan))
    return "".join(parts) + "元整"


class SentencePool:
    """无重复地随机取句，取完一轮后重新洗牌。"""

    def __init__(self, rng, templates):
        self.rng = rng
        self.templates = list(templates)
        self.bag = []

    def next(self, fmt):
        if not self.bag:
            self.bag = self.rng.sample(self.templates, len(self.templates))
        return self.bag.pop().format(**fmt)


# ---------------------------------------------------------------------------
# 合同类素材
# ---------------------------------------------------------------------------

GENERIC_CLAUSES = [
    "双方本着平等自愿、诚实信用的原则，经友好协商，就{subject}事宜达成如下约定，以资共同遵守。",
    "任何一方未按本合同约定履行义务的，应当承担继续履行、采取补救措施或者赔偿损失等违约责任。",
    "因不可抗力致使本合同全部或者部分不能履行的，根据不可抗力的影响，部分或者全部免除责任，但法律另有规定的除外。",
    "双方对在签订、履行本合同过程中知悉的对方商业秘密及未公开信息负有保密义务，未经对方书面同意不得向任何第三方披露。",
    "未经对方事先书面同意，任何一方不得将本合同项下的权利或者义务全部、部分转让给第三方。",
    "本合同未尽事宜，由双方另行协商签订补充协议，补充协议与本合同具有同等法律效力。",
    "本合同履行过程中发生争议的，双方应友好协商解决；协商不成的，任何一方均可向{place}有管辖权的人民法院提起诉讼。",
    "双方通过专人送达、邮寄或者电子邮件方式发出的通知，自送达对方确认的地址或者邮箱之日起视为有效送达。",
    "一方变更名称、住所、法定代表人或者联系方式的，应在变更后{n}日内书面通知对方。",
    "本合同自双方法定代表人或授权代表签字并加盖单位公章之日起生效。",
    "本合同一式肆份，甲乙双方各执贰份，各份具有同等法律效力。",
    "本合同附件与本合同具有同等法律效力；附件与正文不一致的，以正文为准。",
    "乙方保证其提供的产品、服务及相关资料不侵犯任何第三方的知识产权，否则应承担由此产生的全部法律责任。",
    "甲方有权对合同履行情况进行监督检查，乙方应当予以配合并如实提供相关资料。",
    "任何一方因自身原因提前终止合同的，应提前{n}日书面通知对方，并赔偿由此给对方造成的实际损失。",
    "双方应遵守国家有关法律、行政法规及行业监管规定，不得从事任何违法违规活动。",
    "本合同项下的所有款项均以人民币计价和结算，除非双方另有书面约定。",
    "本合同所载地址为双方确认的送达地址，适用于合同履行、争议解决等各阶段法律文书的送达。",
    "双方应当妥善保管与本合同有关的文件、凭证和资料，并在合同终止后按照档案管理规定归档保存。",
]

FINANCE_CLAUSES = [
    "贷款人有权对借款人的经营状况、财务状况及借款使用情况进行检查，借款人应如实提供有关资料。",
    "借款人未按约定期限归还借款本金的，自逾期之日起按合同利率上浮百分之五十计收罚息，并对未支付利息计收复利。",
    "本合同项下借款用途为{subject}，未经贷款人书面同意，借款人不得改变借款用途。",
    "借款人提前归还借款的，应提前{n}个工作日向贷款人提出书面申请，经贷款人同意后办理相关手续。",
    "担保人应按本合同约定承担连带保证责任，保证期间为主债务履行期限届满之日起三年。",
    "贷款利率按全国银行间同业拆借中心公布的贷款市场报价利率加{p}个基点确定，并按年调整一次。",
    "借款人出现合并、分立、股权变更等重大事项的，应提前{n}日书面通知贷款人并取得其书面同意。",
    "借款人应按照贷款人要求提供真实、完整、有效的财务报表及经营资料，并配合贷款人开展贷后管理。",
]

LEASE_CLAUSES = [
    "租赁期间，甲方保证对租赁房屋享有合法的所有权或者处分权，并保证房屋符合安全使用条件。",
    "乙方应按月支付租金，租金标准为每月人民币{amount}元，于每月{n}日前支付至甲方指定账户。",
    "未经甲方书面同意，乙方不得擅自改变房屋结构或者将房屋转租、转借给第三方使用。",
    "租赁期满或合同解除后，乙方应于{n}日内腾退房屋，并结清租金、水电等相关费用。",
    "甲方负责房屋主体结构的维修；因乙方使用不当造成损坏的，由乙方负责修复或者赔偿。",
    "租赁期间产生的水费、电费、物业费、网络费等费用，除双方另有约定外，由乙方承担。",
    "乙方如需对房屋进行装修或者增设附属设施，应事先取得甲方书面同意，并遵守物业管理规约。",
    "因城市建设、征收拆迁等原因导致合同无法继续履行的，双方互不承担违约责任，租金按实际使用天数结算。",
]

SERVICE_CLAUSES = [
    "乙方应按照本合同约定的服务范围、标准和进度提供服务，并保证服务人员具备相应资质。",
    "甲方应在收到乙方交付成果后{n}个工作日内完成验收，逾期未提出书面异议的视为验收合格。",
    "服务费用总额为人民币{amount}元，甲方按照{subject}进度分期支付。",
    "乙方在提供服务过程中形成的阶段性成果及最终成果，其知识产权归属由双方另行约定。",
    "乙方应指定专人负责本项目的沟通与协调，并定期向甲方提交工作进展报告。",
    "甲方应为乙方开展服务提供必要的配合，包括提供资料、安排访谈及协调相关人员。",
    "乙方对其服务人员的用工行为承担全部责任，服务人员与甲方不存在劳动关系。",
    "因乙方原因导致服务进度延误的，每延误一日，乙方应按合同总金额的千分之一向甲方支付违约金。",
]

NDA_CLAUSES = [
    "本协议所称保密信息，是指一方以书面、口头、电子或者其他形式向另一方披露的、标注或者应当视为保密的技术信息和经营信息。",
    "未经披露方书面同意，接收方不得向任何第三方披露保密信息，亦不得将保密信息用于本协议约定之外的用途。",
    "接收方应采取不低于保护自身同类信息的谨慎程度保护保密信息，并确保其员工、顾问遵守本协议约定。",
    "保密义务不因本协议的终止、解除或者履行完毕而失效，保密期限为自本协议签署之日起{n}年。",
    "接收方违反保密义务的，应向披露方支付违约金人民币{amount}元，并赔偿由此造成的全部损失。",
    "下列信息不属于保密信息：接收方在披露前已合法知悉的信息、非因接收方原因进入公有领域的信息以及依法应当披露的信息。",
    "接收方仅可为评估双方合作可行性之目的使用保密信息，未经披露方同意不得进行反向工程或者复制。",
    "本协议终止后，接收方应按照披露方的要求返还或者销毁全部保密信息及其复制件，并出具书面确认。",
]

PURCHASE_CLAUSES = [
    "乙方应按照本合同约定的品名、规格、数量、质量标准及交付时间向甲方交付货物。",
    "货物到达甲方指定地点后，甲方应在{n}个工作日内组织验收，验收合格后签署验收单。",
    "货物价款总额为人民币{amount}元，甲方在验收合格并收到合规发票后{n}日内支付。",
    "乙方应提供不少于{n}年的质量保证期，质保期内出现质量问题的，乙方应在收到通知后及时免费维修或者更换。",
    "货物毁损、灭失的风险自交付并验收合格之时起由甲方承担，此前由乙方承担。",
    "乙方应随货提供产品合格证、使用说明书、保修凭证及其他相关技术资料。",
    "甲方有权对货物进行抽检，抽检不合格的，乙方应无条件更换并承担由此产生的全部费用。",
    "乙方不得以任何形式向甲方工作人员提供不正当利益，否则甲方有权解除合同并要求赔偿损失。",
]

LABOR_CLAUSES = [
    "乙方应按照甲方依法制定的规章制度和岗位职责要求，认真履行工作职责，按时完成工作任务。",
    "甲方根据生产经营需要及乙方的工作能力、表现，可以依法调整乙方的工作岗位和工作地点，乙方应予配合。",
    "甲方应按照国家规定为乙方缴纳基本养老保险、基本医疗保险、失业保险、工伤保险和生育保险。",
    "乙方享有国家规定的法定节假日、年休假、婚假、产假等假期，假期期间的工资待遇按国家规定执行。",
    "甲方应建立健全劳动安全卫生制度，为乙方提供符合国家规定的劳动安全卫生条件和必要的劳动防护用品。",
    "乙方应遵守甲方的保密制度，对在工作中知悉的甲方商业秘密、技术秘密及其他未公开信息负有保密义务。",
    "乙方在合同期内不得同时与其他用人单位建立劳动关系，不得从事与甲方有竞争关系的业务。",
    "甲乙双方解除或者终止劳动合同，应当按照《中华人民共和国劳动合同法》的规定办理工作交接手续。",
    "甲方违法解除劳动合同的，应当按照经济补偿标准的二倍向乙方支付赔偿金。",
    "乙方严重违反甲方规章制度或者严重失职、营私舞弊，给甲方造成重大损害的，甲方可以解除本合同。",
    "本合同期满前{n}日，双方应就是否续订劳动合同进行协商；一方不同意续订的，应书面通知对方。",
    "因履行本合同发生争议的，双方可协商解决；协商不成的，可依法向{place}劳动人事争议仲裁委员会申请仲裁。",
]

CANONICAL_SECTIONS = [
    "定义与解释", "合同标的与范围", "合同金额与支付", "双方权利与义务", "履行期限与交付",
    "验收与质量保证", "知识产权", "保密条款", "违约责任", "不可抗力",
    "合同变更与解除", "争议解决", "通知与送达", "其他约定",
]

ITEM_SENTENCES = [
    "按照本合同约定的标准和时间节点完成相应工作，并提交书面成果。",
    "对因履行本合同而取得的对方资料承担保密义务，不得用于本合同之外的用途。",
    "配合对方开展验收、审计及监督检查工作，并在合理期限内答复相关问询。",
    "及时书面告知对方可能影响合同履行的重大事项，包括但不限于主体资格、经营状况的变化。",
    "保证其提供的资料真实、准确、完整，不存在虚假记载、误导性陈述或者重大遗漏。",
]

CONTRACT_KINDS = {
    "loan": {
        "title": "流动资金借款合同",
        "code": "JK",
        "subject": "流动资金借款",
        "need": "补充生产经营所需流动资金",
        "clauses": FINANCE_CLAUSES,
        "terms": lambda rng, amount, date: [
            ("借款金额", f"人民币 {amount:,} 元（大写：{rmb_upper(amount)}）"),
            ("借款期限", f"{rng.choice([12, 24, 36])} 个月，自首次提款之日起计算"),
            ("借款利率", f"按 LPR 加 {rng.choice([35, 50, 65, 80])} 个基点执行，按年调整"),
            ("借款用途", f"{rng.choice(['支付货款', '补充营运资金', '技术研发投入', '设备采购'])}，不得挪作他用"),
            ("还款方式", rng.choice(["按月付息、到期一次性还本", "按月等额本息还款", "按季付息、分期还本"])),
        ],
    },
    "lease": {
        "title": "房屋租赁合同",
        "code": "ZL",
        "subject": "房屋租赁",
        "need": "租赁办公场所用于日常经营",
        "clauses": LEASE_CLAUSES,
        "terms": lambda rng, amount, date: [
            ("租赁房屋", f"{rand_address(rng)}，建筑面积约 {rng.randint(80, 1600)} 平方米"),
            ("租赁期限", f"{rng.choice([12, 24, 36])} 个月，自 {date} 起至 {rand_date(rng)[0] + 2} 年同期止"),
            ("租金标准", f"每月人民币 {amount:,} 元（含物业费）"),
            ("押金", f"人民币 {rng.randint(2, 10) * 10000:,} 元，租赁期满无息退还"),
            ("支付方式", "押一付三，每期提前 {0} 日支付".format(rng.choice([5, 7, 10]))),
        ],
    },
    "service": {
        "title": "技术服务合同",
        "code": "JS",
        "subject": "技术开发与技术服务",
        "need": "委托乙方提供系统开发及配套技术服务",
        "clauses": SERVICE_CLAUSES,
        "terms": lambda rng, amount, date: [
            ("服务内容", rng.choice(["信息系统开发与部署", "数据分析平台建设", "智能算法模型研发", "设备检测与运维服务"])),
            ("服务期限", f"自 {date} 起 {rng.choice([6, 9, 12, 18])} 个月"),
            ("服务费用", f"人民币 {amount:,} 元（大写：{rmb_upper(amount)}）"),
            ("验收标准", "以双方确认的需求说明书及技术指标为准，通过验收测试后签署验收报告"),
            ("付款方式", f"合同签订后支付 30%，中期验收支付 40%，终验合格后支付 30%"),
        ],
    },
    "nda": {
        "title": "保密协议",
        "code": "BM",
        "subject": "商业秘密保护",
        "need": "就潜在合作事宜进行洽谈并可能接触对方保密信息",
        "clauses": NDA_CLAUSES,
        "terms": None,
    },
    "purchase": {
        "title": "货物采购合同",
        "code": "CG",
        "subject": "设备采购",
        "need": "采购生产经营所需的设备及配套材料",
        "clauses": PURCHASE_CLAUSES,
        "terms": lambda rng, amount, date: [
            ("采购标的", rng.choice(["服务器及存储设备", "工业检测设备", "办公自动化设备", "实验室分析仪器"])),
            ("数量", f"{rng.randint(5, 200)} 台（套）"),
            ("合同总价", f"人民币 {amount:,} 元（大写：{rmb_upper(amount)}）"),
            ("交付时间", f"{date} 前交付至甲方指定地点"),
            ("质量保证", f"验收合格之日起 {rng.choice([1, 2, 3])} 年"),
        ],
    },
    "labor": {
        "title": "劳动合同书",
        "code": "LD",
        "subject": "劳动用工",
        "need": "与乙方建立劳动关系并明确双方权利义务",
        "clauses": LABOR_CLAUSES,
        "terms": lambda rng, amount, date: [
            ("合同期限", f"固定期限 {rng.choice([2, 3, 5])} 年，自 {date} 起至 "
                     f"{rand_date(rng)[0] + 3} 年同期止"),
            ("工作岗位", rng.choice(["软件工程师", "数据分析师", "产品经理", "财务会计",
                                 "行政专员", "质量工程师", "市场经理"])),
            ("工作地点", rand_address(rng)),
            ("工作时间", rng.choice(["标准工时制，每日工作 8 小时，每周工作 5 天",
                                 "综合计算工时制，按季度综合计算工作时间"])),
            ("劳动报酬", f"每月人民币 {amount:,} 元（税前），于次月 15 日前发放"),
            ("试用期", f"{rng.choice([1, 2, 3, 6])} 个月，试用期工资为约定的 80%"),
            ("社会保险", "甲方依法为乙方缴纳五险一金，个人部分由甲方代扣代缴"),
        ],
    },
}


def gen_contract(rng, kind):
    cfg = CONTRACT_KINDS[kind]
    a, b = rand_company(rng), rand_company(rng)
    while b == a:
        b = rand_company(rng)
    pa, pb = rand_person(rng), rand_person(rng)
    addr_a, addr_b = rand_address(rng), rand_address(rng)
    date = date_cn(rng)
    place = rng.choice(CITIES)
    amount = rng.randint(20, 3000) * 10000
    doc_no = f"{cfg['code']}-{rng.randint(2020, 2025)}-{rng.randint(100, 9999):04d}"

    fmt = dict(subject=cfg["subject"], place=place,
               n=rng.choice([5, 7, 10, 15, 30]), p=rng.choice([5, 10, 15, 20, 30]),
               amount=f"{amount:,}")

    blocks = [
        ("title", cfg["title"]),
        ("meta", f"合同编号：{doc_no}"),
        ("meta", f"签订地点：{rng.choice(CITIES)}市"),
        ("spacer", 12),
    ]

    # 双方信息表
    rows = [
        ["甲方（全称）", a, "乙方（全称）", b],
        ["法定代表人", pa, "法定代表人", pb],
        ["住所", addr_a, "住所", addr_b],
        ["联系人", rand_person(rng), "联系人", rand_person(rng)],
        ["联系电话", rand_phone(rng), "联系电话", rand_phone(rng)],
    ]
    blocks.append(("table", {"rows": rows, "widths": [78, 148, 78, 147]}))

    intro = (f"鉴于甲方拟{cfg['need']}，乙方具备相应的资质、能力与经验，双方根据"
             f"《中华人民共和国民法典》及相关法律法规的规定，本着平等自愿、诚实信用的原则，"
             f"经友好协商，就{cfg['subject']}事宜达成如下协议，以资共同遵守。")
    blocks.append(("p", intro))

    if cfg["terms"]:
        blocks.append(("h2", "第一条　主要条款"))
        blocks.append(("table", {"rows": cfg["terms"](rng, amount, date),
                                 "widths": [110, 341], "kv": True}))

    # 条款正文
    pool = SentencePool(rng, GENERIC_CLAUSES + cfg["clauses"])
    sections = [s for s in CANONICAL_SECTIONS if rng.random() > 0.08]
    if len(sections) < 11:
        sections = CANONICAL_SECTIONS

    for i, sec in enumerate(sections):
        blocks.append(("h2", f"第{CN_ORD[i + (1 if cfg['terms'] else 0)]}条　{sec}"))
        for _ in range(rng.randint(2, 3)):
            text = pool.next(fmt)
            if rng.random() < 0.65:
                text += pool.next(fmt)
            blocks.append(("p", text))
        if rng.random() < 0.45:
            items = rng.sample(ITEM_SENTENCES, rng.randint(2, 3))
            for j, item in enumerate(items):
                blocks.append(("item", f"（{CN_ORD[j]}）{item}"))

    blocks.append(("p", "（以下无正文，为签署页）"))
    blocks.append(("spacer", 26))

    sig_a = (f"甲方（盖章）：<br/><br/>{a}<br/><br/>"
             f"法定代表人或授权代表（签字）：<br/><br/>"
             f"日期：{date}")
    sig_b = (f"乙方（盖章）：<br/><br/>{b}<br/><br/>"
             f"法定代表人或授权代表（签字）：<br/><br/>"
             f"日期：{date}")
    blocks.append(("sig", (sig_a, sig_b)))

    meta = {
        "title": cfg["title"],
        "header": f"{a}　{cfg['title']}",
        "doc_no": doc_no,
    }
    return meta, blocks


# ---------------------------------------------------------------------------
# 论文 / 报告素材
# ---------------------------------------------------------------------------

TOPICS = [
    ("计算机视觉", ["目标检测", "语义分割", "行人重识别", "遥感图像解译", "医学影像分析"],
     ["卷积神经网络", "注意力机制", "多尺度特征融合", "Transformer", "对比学习"],
     ["mAP", "IoU", "F1 值", "准确率"], ["COCO", "Cityscapes", "ImageNet", "自建数据集"]),
    ("自然语言处理", ["机器翻译", "文本分类", "智能问答", "信息抽取", "情感分析"],
     ["预训练语言模型", "注意力机制", "提示学习", "知识蒸馏", "图神经网络"],
     ["BLEU", "F1 值", "准确率", "ROUGE-L"], ["WMT", "CLUE", "THUCNews", "自建语料库"]),
    ("材料科学", ["锂电池正极材料", "钙钛矿太阳能电池", "高温合金", "二维材料"],
     ["第一性原理计算", "分子动力学模拟", "原位表征", "机器学习势函数", "水热合成"],
     ["能量密度", "转换效率", "循环寿命"], ["Materials Project", "自建实验数据集"]),
    ("生物医学", ["肿瘤早期筛查", "蛋白质结构预测", "医学图像分割"],
     ["多模态融合", "迁移学习", "深度残差网络", "自监督预训练", "知识图谱"],
     ["AUC", "灵敏度", "特异性"], ["LUNA16", "BraTS", "自建临床数据集"]),
    ("通信工程", ["信道估计", "大规模 MIMO", "边缘缓存", "无线资源分配"],
     ["深度展开网络", "联邦学习", "强化学习", "压缩感知", "图神经网络"],
     ["误码率", "吞吐量", "时延"], ["3GPP 信道模型", "自建仿真平台"]),
]

PAPER_SENTENCES = [
    "近年来，随着{tech}的快速发展，{task}在{field}中的应用受到学术界与工业界的广泛关注。",
    "然而，现有方法在{problem}方面仍存在明显不足，难以满足实际应用对精度与效率的要求。",
    "针对上述问题，本文提出了一种{method}，通过{tech2}对{object}进行建模与优化。",
    "具体而言，该方法首先{step1}，随后{step2}，从而有效提升了模型的{ability}。",
    "为验证所提方法的有效性，本文在{dataset}上与多种代表性方法进行了系统对比。",
    "实验结果表明，所提方法在{metric}指标上取得了{value}的成绩，相较基线模型提升了{delta}%。",
    "消融实验进一步验证了{module}模块对整体性能的贡献，去掉该模块后{metric}下降约{delta2}个百分点。",
    "从实验结果可以看出，{observation}，这与本文的理论分析基本一致。",
    "在计算效率方面，所提模型的参数量约为{params}M，单张图像推理时间约为{time}ms，具有较好的实时性。",
    "上述结果说明，该方法在保证精度的同时兼顾了计算开销，具备一定的工程应用价值。",
    "未来工作将进一步探索{tech2}在{field2}中的应用，并尝试将模型部署到资源受限的边缘设备。",
    "综上所述，本文围绕{task}问题开展了系统性研究，在方法设计与实验验证方面取得了阶段性成果。",
]

PROBLEMS = ["复杂背景下目标尺度差异大", "标注数据稀缺", "类别分布不均衡", "跨域泛化能力不足",
            "计算资源受限", "长尾分布", "噪声干扰严重"]
STEPS = ["利用多尺度特征提取网络对输入数据进行表征", "引入注意力机制对关键区域进行加权",
         "构建轻量级解码模块以恢复空间细节", "采用对比学习策略增强特征的判别能力",
         "设计自适应阈值策略以提升检测稳定性", "通过知识蒸馏将大模型能力迁移至轻量网络"]
ABILITY = ["特征表达能力", "收敛速度", "鲁棒性", "泛化性能", "检测精度"]
OBSERVATIONS = ["多尺度特征融合能够显著改善小目标的检测效果", "注意力模块有助于抑制背景噪声的干扰",
                "所提方法在参数量增加有限的情况下取得了更高的精度", "数据增强策略对模型性能提升贡献明显"]

PAPER_METHODS = ["多尺度注意力网络", "改进的 Transformer 架构", "双分支融合框架",
                 "图神经网络模型", "端到端可学习框架", "轻量级级联网络"]


def gen_paper(rng):
    field, tasks, techs, metrics, datasets = rng.choice(TOPICS)
    task = rng.choice(tasks)
    method = rng.choice(PAPER_METHODS)
    title = rng.choice([
        f"基于{method}的{task}方法研究",
        f"面向复杂场景的{task}关键技术研究",
        f"{method}驱动的{task}模型设计与实现",
        f"融合多尺度特征的{task}算法优化",
    ])
    authors = "，".join(rand_person(rng) for _ in range(rng.randint(2, 4)))
    aff = (f"（{rng.choice(UNIVERSITIES)}　{rng.choice(COLLEGES)}，"
           f"{rng.choice(CITIES)}　{rng.randint(100000, 999999)}）")
    dataset = rng.choice(datasets)
    metric = rng.choice(metrics)
    metric2 = rng.choice([m for m in metrics if m != metric])
    value = round(rng.uniform(62, 96), 2)
    delta = round(rng.uniform(1.2, 9.8), 2)

    fmt = dict(
        tech=rng.choice(techs), tech2=rng.choice(techs), task=task, field=field,
        field2=rng.choice(["智能制造", "智慧医疗", "自动驾驶", "工业质检", "城市治理"]),
        problem=rng.choice(PROBLEMS), method=method, object=rng.choice(["输入特征", "关键区域", "时序依赖", "多源数据"]),
        step1=rng.choice(STEPS), step2=rng.choice([s for s in STEPS if s != ""]),
        ability=rng.choice(ABILITY), dataset=dataset, metric=metric, value=value,
        delta=delta, module=rng.choice(["注意力", "多尺度融合", "特征对齐", "损失函数"]),
        delta2=round(rng.uniform(0.5, 3.5), 2), observation=rng.choice(OBSERVATIONS),
        params=round(rng.uniform(3.5, 68), 1), time=round(rng.uniform(8, 120), 1),
    )
    pool = SentencePool(rng, PAPER_SENTENCES)

    abstract = (f"针对{task}中{fmt['problem']}的问题，本文提出了一种基于{method}的解决方案。"
                f"该方法首先{fmt['step1']}，然后{fmt['step2']}，最后结合{fmt['tech2']}完成特征融合与决策。"
                f"在{dataset}上的实验结果表明，所提方法的{metric}达到{value}，"
                f"相较基线模型提升了{delta}%，验证了方法的有效性与鲁棒性。")

    blocks = [
        ("title", title),
        ("meta", authors),
        ("meta", aff),
        ("spacer", 8),
        ("h2", "摘　要"),
        ("p", abstract),
        ("p", f"关键词：{task}；{method}；{fmt['tech']}；{dataset}"),
        ("h1", "1　引言"),
    ]
    for _ in range(4):
        blocks.append(("p", pool.next(fmt) + (pool.next(fmt) if rng.random() < 0.6 else "")))

    blocks.append(("h1", "2　相关工作"))
    for _ in range(3):
        blocks.append(("p", pool.next(fmt) + (pool.next(fmt) if rng.random() < 0.7 else "")))

    blocks.append(("h1", "3　方法"))
    blocks.append(("h2", "3.1　总体框架"))
    blocks.append(("p", pool.next(fmt) + pool.next(fmt)))
    blocks.append(("h2", "3.2　特征提取与融合"))
    for _ in range(3):
        blocks.append(("p", pool.next(fmt)))
    blocks.append(("h2", "3.3　损失函数与优化策略"))
    blocks.append(("p", pool.next(fmt) + pool.next(fmt)))

    blocks.append(("h1", "4　实验与分析"))
    blocks.append(("h2", "4.1　数据集与实验设置"))
    blocks.append(("p", pool.next(fmt) + pool.next(fmt)))
    blocks.append(("h2", "4.2　对比实验"))
    rows = [["方法", "年份", metric, metric2]]
    for name in ["YOLOv5", "Faster R-CNN", "Deformable DETR", "本文方法"]:
        rows.append([name, str(rng.randint(2019, 2025)),
                     f"{rng.uniform(55, 90):.2f}", f"{rng.uniform(60, 92):.2f}"])
    rows[-1][2] = f"{value:.2f}"
    blocks.append(("table", {"rows": rows, "widths": [150, 80, 110, 111], "header": True}))
    blocks.append(("p", pool.next(fmt) + pool.next(fmt)))
    blocks.append(("h2", "4.3　消融实验"))
    blocks.append(("p", pool.next(fmt) + pool.next(fmt)))
    blocks.append(("p", pool.next(fmt)))

    blocks.append(("h1", "5　结论"))
    blocks.append(("p", pool.next(fmt) + pool.next(fmt)))
    blocks.append(("p", pool.next(fmt)))

    blocks.append(("h1", "参考文献"))
    for i in range(1, 9):
        au = "，".join(rand_person(rng) for _ in range(rng.randint(2, 3)))
        blocks.append(("ref", f"[{i}] {au}. 基于{rng.choice(techs)}的{task}方法[J]. "
                              f"{rng.choice(JOURNALS)}, {rng.randint(2018, 2025)}, "
                              f"{rng.randint(38, 48)}({rng.randint(1, 12)}): "
                              f"{rng.randint(100, 900)}-{rng.randint(901, 1400)}."))

    meta = {"title": title, "header": title, "doc_no": f"论文-{rng.randint(1000, 9999)}"}
    return meta, blocks


def gen_report(rng):
    project = rng.choice(["智能视觉检测", "工业设备预测性维护", "多源数据融合分析", "边缘智能计算",
                          "语音交互系统", "知识图谱构建"])
    title = f"{project}技术研究报告"
    authors = "，".join(rand_person(rng) for _ in range(rng.randint(2, 3)))
    fmt = dict(
        tech=rng.choice(["深度学习", "知识图谱", "联邦学习", "强化学习", "多模态融合"]),
        tech2=rng.choice(["注意力机制", "迁移学习", "模型压缩", "边缘推理"]),
        task=project, field=rng.choice(["工业制造", "能源电力", "交通物流", "医疗健康"]),
        field2=rng.choice(["工业互联网", "智慧城市", "智能制造", "数字孪生"]),
        problem=rng.choice(PROBLEMS), method=rng.choice(PAPER_METHODS),
        object="关键特征", step1=rng.choice(STEPS), step2=rng.choice(STEPS),
        ability=rng.choice(ABILITY), dataset=rng.choice(["自建测试集", "公开基准集"]),
        metric="准确率", value=round(rng.uniform(80, 97), 2), delta=round(rng.uniform(2, 8), 2),
        module="特征融合", delta2=round(rng.uniform(0.5, 3), 2),
        observation=rng.choice(OBSERVATIONS), params=round(rng.uniform(5, 50), 1),
        time=round(rng.uniform(10, 90), 1),
    )
    pool = SentencePool(rng, PAPER_SENTENCES)

    blocks = [
        ("title", title),
        ("meta", f"编制单位：{rand_company(rng)}"),
        ("meta", f"编制人：{authors}"),
        ("meta", f"报告日期：{date_cn(rng)}"),
        ("meta", f"文档编号：BG-{rng.randint(2020, 2025)}-{rng.randint(100, 999)}"),
        ("spacer", 10),
        ("h1", "1　项目背景"),
    ]
    for _ in range(4):
        blocks.append(("p", f"随着{fmt['tech']}在{fmt['field']}领域的深入应用，{project}逐渐成为"
                            f"提升生产效率与服务质量的关键手段。" + pool.next(fmt)))

    blocks.append(("h1", "2　研究目标与内容"))
    for _ in range(4):
        blocks.append(("p", pool.next(fmt) + (pool.next(fmt) if rng.random() < 0.7 else "")))

    blocks.append(("h1", "3　技术方案"))
    blocks.append(("h2", "3.1　总体架构"))
    for _ in range(2):
        blocks.append(("p", pool.next(fmt)))
    blocks.append(("h2", "3.2　关键模块设计"))
    for _ in range(3):
        blocks.append(("p", pool.next(fmt)))
    blocks.append(("h2", "3.3　数据与模型管理"))
    for _ in range(3):
        blocks.append(("p", pool.next(fmt) + (pool.next(fmt) if rng.random() < 0.5 else "")))
    blocks.append(("h2", "3.4　部署与运维方案"))
    for _ in range(2):
        blocks.append(("p", pool.next(fmt)))

    blocks.append(("h1", "4　测试与验证"))
    blocks.append(("p", f"为验证系统性能，项目组在{fmt['dataset']}上开展了多轮测试，"
                        f"测试环境为 8 核 CPU、32GB 内存、单卡 GPU 的服务器。"))
    rows = [["测试项", "指标", "目标值", "实测值"],
            ["功能完整性", "用例通过率", "100%", f"{rng.uniform(98, 100):.1f}%"],
            ["响应性能", "平均响应时间", "≤ 500 ms", f"{rng.uniform(120, 480):.1f} ms"],
            ["识别精度", fmt["metric"], "≥ 90%", f"{fmt['value']:.2f}%"],
            ["并发能力", "QPS", "≥ 1000", f"{rng.randint(1000, 3200)}"]]
    blocks.append(("table", {"rows": rows, "widths": [110, 110, 110, 121], "header": True}))
    blocks.append(("p", pool.next(fmt)))
    blocks.append(("p", pool.next(fmt)))

    blocks.append(("h1", "5　结论与建议"))
    for _ in range(3):
        blocks.append(("p", pool.next(fmt)))
    blocks.append(("p", "建议后续在真实生产环境中持续开展小范围试点，结合业务反馈迭代优化模型与流程，"
                        "并同步完善数据治理、权限管理与运维监控等配套机制。"))

    blocks.append(("spacer", 24))
    sig = (f"编制单位（盖章）：<br/><br/>{rand_company(rng)}<br/><br/>"
           f"日期：{date_cn(rng)}")
    blocks.append(("sig", (sig, "")))

    meta = {"title": title, "header": title, "doc_no": f"BG-{rng.randint(1000, 9999)}"}
    return meta, blocks


def gen_confirmation(rng):
    title = rng.choice(["文件签收及用印确认书", "资料接收确认书", "签名确认书"])
    unit = rand_company(rng)
    person = rand_person(rng)
    doc_no = f"QR-{rng.randint(2020, 2025)}-{rng.randint(100, 999)}"
    date = date_cn(rng)
    fmt = dict(subject="资料交接", place=rng.choice(CITIES), n=rng.choice([5, 7, 10]),
               p=rng.choice([5, 10, 20]), amount=f"{rng.randint(1, 50) * 10000:,}")
    pool = SentencePool(rng, GENERIC_CLAUSES)

    blocks = [
        ("title", title),
        ("meta", f"编号：{doc_no}"),
        ("spacer", 10),
    ]
    rows = [
        ["单位名称", unit, "统一社会信用代码", f"91{rng.randint(100000, 999999)}{rng.randint(10000000, 99999999)}"],
        ["经办人", person, "联系电话", f"138{rng.randint(10000000, 99999999)}"],
        ["办理事项", f"{title.replace('书', '')}", "办理日期", date],
    ]
    blocks.append(("table", {"rows": rows, "widths": [100, 140, 100, 111]}))

    blocks.append(("p", f"本单位（本人）于 {date} 向办理单位提交下列文件资料，"
                        f"并对所提交材料的真实性、合法性负责。现就文件签收及相关事项确认如下："))
    blocks.append(("h2", "一、文件清单"))
    items = [["序号", "文件名称", "份数", "页数", "备注"],
             ["1", rng.choice(["营业执照复印件", "授权委托书", "身份证明文件", "资质证书"]),
              str(rng.randint(1, 3)), str(rng.randint(1, 30)), "加盖公章"],
             ["2", rng.choice(["申请表", "承诺书", "合同原件", "项目说明"]),
              str(rng.randint(1, 3)), str(rng.randint(2, 60)), "原件"],
             ["3", rng.choice(["财务报表", "审计报告", "验收材料", "技术方案"]),
              str(rng.randint(1, 2)), str(rng.randint(5, 120)), "复印件"],
             ["4", "其他补充材料", str(rng.randint(1, 2)), str(rng.randint(1, 20)), "—"]]
    blocks.append(("table", {"rows": items, "widths": [50, 180, 60, 60, 101], "header": True}))

    blocks.append(("h2", "二、确认事项"))
    for i in range(6):
        blocks.append(("item", f"（{CN_ORD[i]}）{pool.next(fmt)}"))
    blocks.append(("p", "本单位（本人）已仔细阅读并充分理解上述内容，确认所提交文件真实、完整、有效，"
                        "同意按照相关规定办理后续手续。"))

    blocks.append(("h2", "三、其他事项"))
    for _ in range(8):
        blocks.append(("p", pool.next(fmt) + (pool.next(fmt) if rng.random() < 0.6 else "")))
    blocks.append(("p", "本确认书自双方签字（盖章）之日起生效，一式贰份，双方各执壹份，"
                        "具有同等法律效力。"))

    blocks.append(("spacer", 30))
    sig_a = (f"单位（盖章）：<br/><br/>{unit}<br/><br/>"
             f"经办人（签字）：<br/><br/>日期：{date}")
    sig_b = (f"受理人（签字）：<br/><br/><br/><br/>"
             f"受理日期：{date}")
    blocks.append(("sig", (sig_a, sig_b)))

    meta = {"title": title, "header": title, "doc_no": doc_no}
    return meta, blocks


STATEMENT_SENTENCES = [
    "本单位就{subject}有关事项作出如下郑重声明，并对其真实性、准确性和完整性承担法律责任。",
    "本单位系依法设立并有效存续的企业法人，具有独立承担民事责任的能力，未被列入严重违法失信名单。",
    "本单位在{place}依法开展经营活动，相关资质证书、许可证件均在有效期内，不存在超范围经营的情形。",
    "本单位已按照有关法律法规及主管部门的要求，建立健全内部管理制度和风险控制机制。",
    "本单位承诺所提交的全部文件、资料及数据均真实、合法、有效，不存在伪造、变造或者隐瞒重要事实的情形。",
    "本单位承诺不向任何第三方泄露在业务合作过程中知悉的对方商业秘密及未公开信息。",
    "本单位确认与相关方之间不存在尚未披露的关联关系、利益冲突或者其他可能影响公正性的情形。",
    "本单位承诺自愿接受主管部门及合作方的监督检查，并按要求及时提供补充说明和证明材料。",
    "如本单位上述声明存在虚假、误导性陈述或者重大遗漏，愿承担由此产生的全部法律责任。",
    "本单位同意因本声明引发的争议，由{place}有管辖权的人民法院管辖。",
    "本声明自本单位加盖公章之日起生效，有效期至{subject}相关事项办理完毕之日止。",
    "本单位保证在声明事项发生重大变化时，于{n}个工作日内书面告知相关方，并重新提交声明材料。",
]


def gen_statement(rng):
    subject = rng.choice(["项目投标资料真实性", "合同履约情况", "知识产权归属", "数据使用与保密",
                          "产品质量与合规性", "文件签章效力", "资信状况"])
    title = f"关于{subject}的声明"
    company = rand_company(rng)
    place = rng.choice(CITIES)
    date = date_cn(rng)
    fmt = dict(subject=subject, company=company, place=place,
               n=rng.choice([3, 5, 7, 10]), amount=f"{rng.randint(10, 500) * 10000:,}")
    pool = SentencePool(rng, STATEMENT_SENTENCES)

    blocks = [
        ("title", title),
        ("meta", f"声明编号：SM-{rng.randint(2020, 2025)}-{rng.randint(100, 999):03d}"),
        ("meta", f"声明单位：{company}"),
        ("meta", f"声明日期：{date}"),
        ("spacer", 12),
        ("h2", "一、基本情况"),
    ]
    rows = [
        ["声明单位", company, "统一社会信用代码", f"91{rng.randint(100000, 999999)}{rng.randint(10000000, 99999999)}"],
        ["法定代表人", rand_person(rng), "注册地址", rand_address(rng)],
        ["联系人", rand_person(rng), "联系电话", rand_phone(rng)],
        ["声明事项", subject, "声明日期", date],
    ]
    blocks.append(("table", {"rows": rows, "widths": [90, 150, 100, 111]}))
    blocks.append(("p", f"本单位{company}现就{subject}相关事项声明如下，请相关单位予以核验。"))

    blocks.append(("h2", "二、声明事项"))
    for i in range(9):
        blocks.append(("p", pool.next(fmt) + (pool.next(fmt) if rng.random() < 0.6 else "")))
    for i in range(7):
        blocks.append(("item", f"（{CN_ORD[i]}）{pool.next(fmt)}"))

    blocks.append(("h2", "三、承诺与法律责任"))
    for _ in range(5):
        blocks.append(("p", pool.next(fmt) + (pool.next(fmt) if rng.random() < 0.5 else "")))
    blocks.append(("p", "本单位已充分了解上述声明事项的法律后果，自愿作出上述承诺，并接受社会监督。"))

    blocks.append(("h2", "四、其他说明"))
    for _ in range(6):
        blocks.append(("p", pool.next(fmt) + (pool.next(fmt) if rng.random() < 0.6 else "")))
    blocks.append(("p", "本声明未尽事宜，按照国家有关法律法规及主管部门的规定执行；"
                        "本声明与相关合同、协议不一致的，以本声明为准。"))

    blocks.append(("spacer", 30))
    sig = (f"声明单位（盖章）：<br/><br/>{company}<br/><br/>"
           f"法定代表人或授权代表（签字）：<br/><br/>日期：{date}")
    blocks.append(("sig", (sig, "")))

    meta = {"title": title, "header": f"{company}　{title}",
            "doc_no": f"SM-{rng.randint(1000, 9999)}"}
    return meta, blocks


def random_document(rng):
    kind = rng.choices(
        ["loan", "labor", "lease", "service", "nda", "purchase",
         "statement", "paper", "report", "confirm"],
        weights=[14, 12, 10, 10, 8, 10, 10, 12, 8, 6],
    )[0]
    if kind == "paper":
        return gen_paper(rng)
    if kind == "report":
        return gen_report(rng)
    if kind == "confirm":
        return gen_confirmation(rng)
    if kind == "statement":
        return gen_statement(rng)
    return gen_contract(rng, kind)


# ---------------------------------------------------------------------------
# 版面与绘制
# ---------------------------------------------------------------------------

def esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_flowables(blocks):
    st = STYLES
    out = []
    for kind, val in blocks:
        if kind == "title":
            out.append(Paragraph(esc(val), st["title"]))
        elif kind == "meta":
            out.append(Paragraph(esc(val), st["meta"]))
        elif kind == "h1":
            out.append(Paragraph(esc(val), st["h1"]))
        elif kind == "h2":
            out.append(Paragraph(esc(val), st["h2"]))
        elif kind == "p":
            out.append(Paragraph(esc(val), st["body"]))
        elif kind == "item":
            out.append(Paragraph(esc(val), st["item"]))
        elif kind == "ref":
            out.append(Paragraph(esc(val), st["ref"]))
        elif kind == "spacer":
            out.append(Spacer(1, val))
        elif kind == "pagebreak":
            out.append(PageBreak())
        elif kind == "table":
            rows = [[Paragraph(esc(c), st["cell"]) for c in row] for row in val["rows"]]
            table = Table(rows, colWidths=val["widths"], repeatRows=1 if val.get("header") else 0)
            style = [
                ("FONTNAME", (0, 0), (-1, -1), FONT),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#777777")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
            if val.get("header"):
                style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDEDED")))
            elif val.get("kv"):
                style.append(("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F5F5F5")))
            else:
                style.append(("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F5F5F5")))
            table.setStyle(TableStyle(style))
            out.append(table)
            out.append(Spacer(1, 6))
        elif kind == "sig":
            a, b = val
            table = Table(
                [[Paragraph(a, st["sig"]), Paragraph(b, st["sig"])]],
                colWidths=[CONTENT_W / 2, CONTENT_W / 2],
            )
            table.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]))
            out.append(KeepTogether([table]))
    return out


def draw_page_deco(canv, meta, total_pages):
    canv.saveState()
    canv.setFont(FONT, 8)
    canv.setFillColor(colors.HexColor("#555555"))
    canv.drawString(MARGIN_L, PAGE_H - 44, meta["header"])
    canv.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 44, meta["doc_no"])
    canv.setStrokeColor(colors.HexColor("#AAAAAA"))
    canv.setLineWidth(0.5)
    canv.line(MARGIN_L, PAGE_H - 50, PAGE_W - MARGIN_R, PAGE_H - 50)
    canv.line(MARGIN_L, 46, PAGE_W - MARGIN_R, 46)

    page_no = canv.getPageNumber()
    total = total_pages if total_pages else page_no
    canv.drawCentredString(PAGE_W / 2, 32, f"第 {page_no} 页　共 {total} 页")
    canv.restoreState()


def draw_seal(canv, spec):
    reader, width, height, x, y, angle = spec
    canv.saveState()
    canv.translate(x + width / 2, y + height / 2)
    canv.rotate(angle)
    canv.drawImage(reader, -width / 2, -height / 2, width=width, height=height, mask="auto")
    canv.restoreState()


def build_document(target, blocks, meta, total_pages=0, seal_specs=None):
    doc = BaseDocTemplate(
        target, pagesize=A4,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R,
        topMargin=MARGIN_T - 20, bottomMargin=MARGIN_B,
        title=meta["title"], author="seal-pdf-generator", creator="seal-pdf-generator",
    )
    frame = Frame(
        MARGIN_L, MARGIN_B, CONTENT_W, PAGE_H - (MARGIN_T - 20) - MARGIN_B,
        id="body", showBoundary=0,
    )

    def on_page(canv, d):
        draw_page_deco(canv, meta, total_pages)

    def on_page_end(canv, d):
        if seal_specs:
            spec = seal_specs.get(canv.getPageNumber())
            if spec:
                draw_seal(canv, spec)

    doc.addPageTemplates([PageTemplate(id="main", frames=[frame],
                                      onPage=on_page, onPageEnd=on_page_end)])
    doc.build(to_flowables(blocks))
    return doc


def load_seal(path):
    """读取印章图片，并把纸张底色转为透明，避免遮挡文字。"""
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im).astype(np.int16)
    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[:, :, :3]
        mx = rgb.max(axis=2)
        mn = rgb.min(axis=2)
        sat = mx - mn                       # 印章油墨通常饱和度较高
        color_alpha = np.clip(sat * 6, 0, 255)
        dark_alpha = np.clip((200 - mn) * 6, 0, 255)
        bg_alpha = np.maximum(color_alpha, dark_alpha)
        arr[:, :, 3] = np.minimum(arr[:, :, 3], bg_alpha)
        im = Image.fromarray(arr.astype(np.uint8))
    return ImageReader(im), im.width, im.height


def plan_seal(rng, reader, img_w, img_h, total_pages):
    """决定印章盖在哪一页、什么位置、多大、旋转多少度。"""
    target_w = rng.uniform(120, 190)
    target_h = target_w * img_h / img_w

    # 60% 盖在末页签署区（右下），40% 随机盖在任意一页正文上
    if rng.random() < 0.6:
        page = total_pages
        x = rng.uniform(PAGE_W * 0.46, PAGE_W - MARGIN_R - target_w - 6)
        y = rng.uniform(MARGIN_B + 6, 250)
    else:
        page = rng.randint(1, total_pages)
        x = rng.uniform(MARGIN_L + 8, PAGE_W - MARGIN_R - target_w - 8)
        y = rng.uniform(MARGIN_B + 20, PAGE_H - MARGIN_T - target_h - 20)

    x = min(max(x, 24), PAGE_W - target_w - 24)
    y = min(max(y, 40), PAGE_H - target_h - 24)
    angle = rng.uniform(-16, 16)
    return {page: (reader, target_w, target_h, x, y, angle)}


PDFS_PER_SEAL = 2      # 每枚印章生成的 PDF 份数
PNG_DPI = 150          # 印章所在页 PNG 的渲染分辨率


def build_annotation(seal_path, out_path, png_path, total_pages, seal_specs):
    """生成印章在 PDF 中的页号与位置标注。

    x/y 为印章包围盒左下角，单位为 point（1/72 英寸），原点在页面左下角。
    """
    page = next(iter(seal_specs))
    _reader, width, height, x, y, angle = seal_specs[page]

    return {
        "seal_image": seal_path.name,
        "pdf_file": out_path.name,
        "png_file": png_path.name,
        "page": page,
        "x": round(x, 2),
        "y": round(y, 2),
        "width": round(width, 2),
        "height": round(height, 2),
        "angle": round(angle, 2),
        "total_pages": total_pages,
        "coordinate": {
            "unit": "point",
            "origin": "bottom-left",
            "page_size": [round(PAGE_W, 2), round(PAGE_H, 2)],
        },
    }


def save_annotation(seal_path, out_path, png_path, total_pages, seal_specs):
    """把印章位置标注写入与 PDF 同名的 JSON 文件。"""
    ann = build_annotation(seal_path, out_path, png_path, total_pages, seal_specs)
    json_path = out_path.with_suffix(".json")
    json_path.write_text(json.dumps(ann, ensure_ascii=False, indent=2), encoding="utf-8")
    return json_path


def export_page_png(pdf_path, png_path, page, dpi=PNG_DPI):
    """把 PDF 中印章所在页渲染为同名 PNG。"""
    with fitz.open(pdf_path) as pdf:
        pix = pdf[page - 1].get_pixmap(dpi=dpi)
        pix.save(str(png_path))
    return png_path


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def parse_args():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="为每枚印章随机生成两份带大段正文的 PDF（含 JSON 标注与页面 PNG）")
    parser.add_argument("--seal-dir", type=Path, default=here / "seal-for-pdf",
                        help="印章图片目录，默认 dataset/seal-for-pdf")
    parser.add_argument("--out-dir", type=Path, default=here / "generated_pdfs",
                        help="输出目录，默认 dataset/generated_pdfs")
    parser.add_argument("--seed", type=int, default=2025, help="随机种子")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 枚印章，0 表示全部")
    return parser.parse_args()


def main():
    args = parse_args()
    seal_dir = args.seal_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    seals = sorted(p for p in seal_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit > 0:
        seals = seals[:args.limit]
    if not seals:
        raise SystemExit(f"未在 {seal_dir} 找到印章图片")

    print(f"共 {len(seals)} 枚印章，每枚生成 {PDFS_PER_SEAL} 份 PDF，输出目录：{out_dir}")
    for idx, seal_path in enumerate(seals, start=1):
        reader, img_w, img_h = load_seal(seal_path)
        for copy_no in range(1, PDFS_PER_SEAL + 1):
            rng = random.Random(args.seed * 100003 + idx * 10 + copy_no)
            meta, blocks = random_document(rng)

            # 第一遍：排版并统计页数
            buffer = io.BytesIO()
            doc = build_document(buffer, blocks, meta)

            # 第二遍：按实际页数规划印章位置并正式输出
            seal_specs = plan_seal(rng, reader, img_w, img_h, doc.page)
            stem = f"{seal_path.stem}_{copy_no}"
            out_pdf = out_dir / f"{stem}.pdf"
            out_png = out_dir / f"{stem}.png"
            build_document(str(out_pdf), blocks, meta,
                           total_pages=doc.page, seal_specs=seal_specs)

            # 同名 JSON 标注 + 印章所在页 PNG
            save_annotation(seal_path, out_pdf, out_png, doc.page, seal_specs)
            page = next(iter(seal_specs))
            export_page_png(out_pdf, out_png, page)

            print(f"[{idx}/{len(seals)}] {seal_path.name} -> {out_pdf.name} "
                  f"（{meta['title']}，{doc.page} 页，印章在第 {page} 页）")

    print("全部完成。")


if __name__ == "__main__":
    main()
