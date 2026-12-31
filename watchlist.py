import re

PROFIT_SECTORS = {
    "빅테크":        ["AAPL", "MSFT", "AMZN", "META", "GOOGL"],
    "AI 반도체":     ["NVDA", "AVGO", "AMD", "MRVL", "CRDO", "ALAB"],
    "메모리":        ["MU", "SNDK", "WDC", "STX"],
    "네트워크/광통신": ["ANET", "CIEN", "LITE", "GLW"],
    "반도체 장비":   ["LRCX", "TER"],
    "엔터프라이즈 SW": ["ORCL"],
}

LOSS_SECTORS = {
    "AI 인프라":      ["CRWV", "NBIS", "IREN", "CIFR", "APLD"],
    "양자컴퓨팅":     ["IONQ", "RGTI"],
    "eVTOL":         ["JOBY"],
    "헬스케어 AI":    ["TEM"],
    "원자력/에너지":  ["UUUU", "SMR", "OKLO"],
    "반도체 장비(적자)": ["AEHR"],
    "반도체(적자)":   ["INTC", "NVTS"],
}

# 두 펀드에는 들어오지만 옵션·실적 워치리스트에는 포함되지 않는 종목의
# 분류도 이 파일에서만 관리한다. PROFIT_TICKERS/LOSS_TICKERS에는 섞지 않는다.
# TIME이 2023-05~2026-10에 담은 미국 회사 137개 중 미분류 56개를 2026-10-10에
# 사업 기준으로 넣었다(각 목록 끝에 덧붙임). 반도체 사업은 AMKR(후공정 외주)·
# AMBA·MBLY(차량·엣지 칩 팹리스)뿐이고, P(구 PSTG)는 낸드를 사서 쓰는 스토리지
# 시스템이라 메모리가 아니다. 핵심광물은 산업재, 가스·LNG·전력장비·ESS는
# 원자력/에너지에 둔다. 폐쇄형 펀드 DXYZ는 회사가 아니라 넣지 않는다.
ETF_SECTORS = {
    "빅테크": ["GOOG"],
    "AI 반도체": [
        "ARM", "QCOM", "TSM", "TSEM", "GFS", "ON", "SIMO", "TXN",
        "ADI", "NXPI", "MCHP", "MPWR", "STM",
        "AMKR", "AMBA", "MBLY",
    ],
    "반도체 장비": ["ASML", "AMAT", "KLAC", "FORM"],
    "엔터프라이즈 SW": [
        "NOW", "CRM", "SNOW", "DDOG", "PANW", "PLTR", "CRWD", "IBM",
        "ACN", "ROP", "SAP", "FTNT",
        "MDB", "DT", "OKTA", "GTLB",
        "AI", "ADBE", "PATH", "WDAY", "SOUN", "TWLO", "BBAI", "RELX", "CXM", "INOD",
    ],
    "AI 인프라": ["NTAP", "DELL", "VRT", "SMCI", "P", "CORZ"],
    "네트워크/광통신": [
        "COHR", "AAOI", "CSCO", "VIAV", "IPGP",
        "5803", "300502", "300308",
    ],
    # CDN/엣지는 광통신 하드웨어가 아니라 인터넷 인프라 SW다. 광모듈 수급
    # 신호를 흐리지 않도록 `네트워크/광통신`과 분리해 별도 섹터로 둔다.
    "인터넷 인프라/CDN": ["NET", "AKAM"],
    # 화합물 반도체 기판(InP/GaAs)은 설계도 장비도 아니라 소재다.
    "반도체 소재": ["AXTI"],
    "원자력/에너지": [
        "BE", "GEV", "034020", "UEC", "FSLR",
        "010120", "267260", "298040",
        "CEG", "VST", "CCJ", "LEU", "BWXT", "ETN", "POWL", "GNRC", "FLNC", "EOSE",
        "NXT", "RUN", "KMI", "LNG", "EQT", "BKR",
    ],
    "핀테크/디지털자산": ["COIN", "HOOD", "MSTR", "CRCL", "IBKR", "LMND"],
    "이커머스/플랫폼": ["EBAY", "MELI", "SE", "CPNG", "APP", "RDDT", "PINS", "PERI", "NRDY"],
    "우주/방산": ["RKLB", "SPCX", "MOG/A", "ASTS", "SATS", "PL"],
    "전기차/자율주행": ["TSLA", "SERV"],
    "양자컴퓨팅": ["QBTS", "QUBT"],
    "헬스케어 AI": ["SDGR", "RXRX"],
    "헬스케어": [
        "LLY", "BIIB", "NTRA", "ILMN", "GILD", "JAZZ", "ONC", "LBRX", "ORKA",
        "VRTX", "ISRG",
    ],
    "메모리": ["000660", "005930", "285A", "440110", "SKHY", "SKHYV"],
    "전자부품/AI 하드웨어": ["009150", "006400", "6981", "FLEX", "VICR"],
    "중국 AI/플랫폼": ["9988", "700", "0043Y0", "2513", "PDD", "BABA", "100", "BIDU"],
    "산업재": ["TKR", "CRS", "MP", "USAR", "CRML", "UAMY"],
    "필수소비재": ["KO"],
    "미디어/게임": ["TTWO", "RBLX", "GETY", "SSTK", "BZFD"],
}

# 만기마다 코드가 바뀌는 파생상품은 고정 티커로 관리할 수 없다. 정규식으로 잡지
# 않으면 롤오버 때마다 조용히 `미분류`로 떨어져 익스포저가 섹터 해석에서 사라진다.
# 예: NQM6(2026-06) → NQU6(2026-09) → NQZ6(2026-12) → NQH7(2027-03)
# 월물 코드: H=3월, M=6월, U=9월, Z=12월
SECTOR_PATTERNS = [
    (re.compile(r"^NQ[HMUZ]\d$"), "지수선물"),
]


def _merge_sector_maps(*sector_maps):
    merged = {}
    for sector_map in sector_maps:
        for sector, tickers in sector_map.items():
            merged.setdefault(sector, []).extend(tickers)
    return merged


SECTOR_MAP = _merge_sector_maps(PROFIT_SECTORS, LOSS_SECTORS, ETF_SECTORS)

TICKER_TO_SECTOR = {t: s for s, tickers in SECTOR_MAP.items() for t in tickers}


def resolve_sector(listing_key, default="미분류"):
    """상장 코드를 섹터로 해석한다. 고정 매핑 우선, 없으면 패턴 규칙."""
    if not listing_key:
        return default
    sector = TICKER_TO_SECTOR.get(listing_key)
    if sector:
        return sector
    for pattern, matched_sector in SECTOR_PATTERNS:
        if pattern.match(listing_key):
            return matched_sector
    return default

PROFIT_TICKERS = [t for tickers in PROFIT_SECTORS.values() for t in tickers]
LOSS_TICKERS   = [t for tickers in LOSS_SECTORS.values()  for t in tickers]

# AI 밸류체인 유니버스. 전고점 거리 분류(`ai_ath_gap.py`) 전용이라 옵션·실적 스캔과
# ETF 섹터 해석(SECTOR_MAP)에는 합치지 않는다. 종목은 yfinance 심볼로 적는다
# (KRX .KS/.KQ, 도쿄 .T, 대만 .TW/.TWO, 선전 .SZ, 홍콩 .HK, 빈 .VI, 독일 .DE, 파리 .PA).
# 여러 층에 걸친 회사는 대표 층 하나에만 둔다. 같은 회사의 다른 상장(GOOG,
# SKHY ADR, 9988)은 이력이 긴 쪽만 둔다.
# 국내 반도체 소부장은 네이버 업종 '반도체와반도체장비' 중 시총 5,000억 원 이상
# (2026-10-02 종가)을 모두 넣었다. 우선주·지주사·주력이 바이오인 곳은 뺐다. 다른
# 업종에 있지만 주력이 반도체 소재·계측인 한솔케미칼·레이크머티리얼즈·원익머트리얼즈·
# 파크시스템스도 넣었다.
# AI 탐방(desk/tour_map.json, 2026-12-08 AI 산업 지도와 함께 삭제)의 물리 공급망 구역(칩·소재·부품·장비·조립·스토리지·
# 데이터센터·전력)에만 있던 상장사도 넣었다(2026-10-05, 27종목). 우라늄·규제 전력회사·
# 태양광·ESS·배터리는 AI 밖 수요가 주가를 정해서, 소프트뱅크그룹은 투자 지주사라서,
# 삼성물산·삼성중공업은 AI 사업이 아직 의향서 단계라서 뺐다. 탐방의 앱·서비스·연구소
# 구역은 넣지 않았다.
AI_UNIVERSE = {
    "칩 설계": {
        "GPU·AI 가속기": ["NVDA", "AMD", "CBRS"],
        "맞춤형 ASIC·디자인하우스": [
            "AVGO", "MRVL", "2454.TW", "3661.TW", "200710.KQ", "399720.KQ", "490470.KQ",
        ],
        "CPU·모바일·IP": ["INTC", "ARM", "QCOM", "SWKS"],
        "인터커넥트 칩": ["CRDO", "ALAB", "RMBS", "MTSI"],
        "아날로그·전력 반도체": [
            "TXN", "ADI", "NXPI", "MCHP", "ON", "MPWR", "STM", "NVTS", "AOSL", "094170.KQ",
        ],
    },
    "파운드리·후공정": {
        "파운드리": ["TSM", "UMC", "GFS", "TSEM", "000990.KS"],
        "OSAT(후공정 외주)": ["ASX", "AMKR", "036540.KQ", "067310.KQ", "131970.KQ", "033640.KQ"],
    },
    "메모리·스토리지": {
        # 삼성전자·SK하이닉스·MU는 NAND도 겸한다. 제주반도체는 팹리스 저전력 메모리,
        # 한양디지텍은 메모리 모듈이다.
        "DRAM·HBM": [
            "005930.KS", "000660.KS", "MU", "2408.TW", "2344.TW", "080220.KQ", "078350.KQ",
        ],
        "NAND·SSD": ["SNDK", "285A.T"],
        "SSD 컨트롤러": ["SIMO", "8299.TWO", "440110.KQ"],
        "HDD": ["STX", "WDC"],
        # TDK는 MLCC도 겸한다.
        "HDD 부품": ["6594.T", "6762.T", "7741.T", "4004.T"],
    },
    "장비·소재·테스트": {
        "전공정 장비(글로벌)": ["AMAT", "LRCX", "KLAC", "ASML", "8035.T"],
        "전공정 장비(국내)": [
            "084370.KQ", "240810.KQ", "036930.KQ", "095610.KQ",
            "403870.KQ", "319660.KQ", "281820.KS", "089970.KQ",
        ],
        # 식각 링·실리콘 부품·석영·세라믹 히터·세정 코팅·RF 전원처럼 장비 안에 들어가는 것.
        "장비 부품·소모품": [
            "064760.KQ", "166090.KQ", "183300.KQ", "388210.KQ",
            "074600.KQ", "059090.KQ", "101160.KQ", "144960.KQ",
        ],
        "팹 설비": ["083450.KQ", "045100.KQ"],
        "HBM·후공정 장비": [
            "042700.KS", "039030.KQ", "031980.KQ", "053610.KQ", "122640.KQ", "089890.KQ",
        ],
        "테스트 장비": [
            "TER", "6857.T", "KEYS", "AEHR", "089030.KQ", "232140.KQ", "086390.KQ", "003160.KS", "092870.KQ",
            "253590.KQ",
        ],
        "검사·계측 장비": ["420770.KQ", "064290.KQ", "140860.KQ"],
        "테스트 소켓·프로브": [
            "FORM", "095340.KQ", "058470.KQ", "252990.KQ",
            "131290.KQ", "425420.KQ", "080580.KQ", "098120.KQ", "219130.KQ",
        ],
        "소재": [
            "ENTG", "357780.KQ", "AXTI", "005290.KQ", "014680.KS", "101490.KQ",
            "102710.KQ", "077360.KQ", "036810.KQ", "281740.KQ", "104830.KQ",
        ],
    },
    "기판·부품": {
        "ABF 필름": ["2802.T"],
        "패키지 기판": [
            # 닛토보는 기판용 저열팽창 유리섬유 천(T-glass)을 만든다.
            "4062.T", "3037.TW", "8046.TW", "3189.TW", "ATS.VI", "3110.T",
            "353200.KS", "007810.KS", "011070.KS", "222800.KQ", "195870.KS",
        ],
        "AI 서버 PCB": ["TTMI", "007660.KS", "356860.KQ"],
        # 삼성전기는 FC-BGA 기판도 겸한다.
        "MLCC": [
            "009150.KS", "6981.T", "6976.T", "2327.TW", "2492.TW",
            "001820.KS", "052710.KQ", "149950.KQ",
        ],
        "MLCC 소재·장비": ["005070.KS", "078600.KQ", "320000.KQ", "306620.KQ"],
        "커넥터": ["APH"],
    },
    "네트워크·광통신": {
        "스위치·네트워크 장비": ["ANET", "CSCO"],
        "광 전송·광모듈": [
            "CIEN", "LITE", "COHR", "AAOI", "FN", "300308.SZ", "300502.SZ", "VIAV", "IPGP",
        ],
        "광섬유·케이블": ["GLW", "5803.T"],
    },
    "서버·시스템": {
        # P(에버퓨어)는 구 퓨어스토리지(PSTG)다.
        "서버·스토리지": ["DELL", "HPE", "SMCI", "NTAP", "P"],
        # 폭스콘·콴타는 엔비디아 랙을 조립하는 대만 ODM, 델타는 서버 전원·냉각이다.
        "EMS·전원 모듈": ["CLS", "FLEX", "2317.TW", "2382.TW", "VICR", "2308.TW"],
    },
    "전력·에너지": {
        # 히타치는 히타치에너지(변압기·송배전) 몫으로 넣었다.
        "전력·냉각 장비": [
            "VRT", "ETN", "SU.PA", "NVT", "MOD", "6501.T", "298040.KS", "010120.KS", "267260.KS",
        ],
        # 캐터필러·커민스는 데이터센터용 가스 발전기·터빈 몫이다.
        "발전 설비": ["GEV", "ENR.DE", "7011.T", "CAT", "CMI", "034020.KS"],
        "발전·연료전지": ["BE", "CEG", "VST", "TLN"],
        "SMR": ["OKLO", "SMR", "XE"],
    },
    "데이터센터": {
        "네오클라우드": ["CRWV", "NBIS"],
        "채굴→AI 전환": ["IREN", "CIFR", "APLD", "WULF", "HUT", "GLXY"],
        "설계·시공": ["FIX", "EME"],
    },
    "빅테크·AI 모델": {
        "미국 빅테크": ["MSFT", "GOOGL", "AMZN", "META", "ORCL", "AAPL"],
        "중국 AI": ["BABA", "2513.HK", "0100.HK"],
    },
    "소프트웨어·보안": {
        "데이터·인프라 SW": ["SNOW", "DDOG", "MDB", "DT", "GTLB"],
        "엣지·CDN": ["NET", "AKAM", "FSLY"],
        "엔터프라이즈 앱": ["PLTR", "NOW", "CRM", "SAP", "ROP"],
        "IT 서비스": ["IBM", "ACN"],
        "보안": ["PANW", "CRWD", "FTNT", "OKTA"],
    },
    "AI 응용": {
        "피지컬·헬스케어 AI": ["TSLA", "TEM"],
    },
}

# 펀드 PDF에 있는 같은 회사의 다른 상장을 AI_UNIVERSE 심볼로 잇는다(위 주석의 '이력이 긴 쪽').
AI_UNIVERSE_ALIASES = {"SKHY": "000660.KS", "SKHYV": "000660.KS", "GOOG": "GOOGL"}
AI_SUBSECTOR = {sym: sub for subs in AI_UNIVERSE.values() for sub, syms in subs.items() for sym in syms}


def resolve_subsector(symbol, default=None):
    """AI_UNIVERSE 소분류(대표 사업 분류). 표시용이며 섹터 상한(SECTOR_MAP)에는 쓰지 않는다."""
    return AI_SUBSECTOR.get(AI_UNIVERSE_ALIASES.get(symbol, symbol), default)


# 나스닥 가속 탭의 '상위 20 — 무슨 회사·최근 뉴스' 카드(desk/accel_context.py, docs/desk_system.md §19.1)가 쓰는
# 회사 설명. 화면 표시 전용이며 가속 순위·잠금·채점과 섹터 상한(SECTOR_MAP)에 쓰지 않는다.
# 범위(2026-12-19 작성): 2026-06-01~12-18 나스닥 상위 100(DV20, §19 n100_members와 같은 거름)에 한 번이라도 든
# 152종목 + 12/18 기준 101~160위 중 새 종목. 사업 기준 업종(PROFILE_GROUPS)으로 묶어 상위 20의 업종 동반 강세를 본다.
# 값: (업종, 영문 이름, 한 줄 설명). 영문 이름의 '|' 뒤는 별칭이다. 뉴스 제목·요약에 이름이나 별칭이 없으면 티커만 겹친
# 다른 회사 기사로 보고 뺀다(예: AAL에 붙은 Anglo American, ANT에 붙은 Anteros Metals).
PROFILE_GROUPS = (
    "반도체", "메모리·저장장치", "반도체 장비·소재", "광통신·네트워크", "AI 데이터센터", "빅테크·AI", "소프트웨어",
    "사이버보안", "금융·핀테크", "코인·비트코인", "우주·항공·방산", "양자컴퓨팅", "자동차", "인터넷·커머스", "여행·항공",
    "미디어·통신", "소비재·유통", "바이오·헬스케어", "전력·에너지", "산업·서비스",
)
COMPANY_PROFILES = {
    # 반도체
    "NVDA": ("반도체", "Nvidia", "AI GPU 1위 — 데이터센터 가속기와 CUDA 소프트웨어"),
    "AMD": ("반도체", "AMD|Advanced Micro Devices", "서버·PC CPU와 AI 가속기(MI 시리즈) 설계"),
    "AVGO": ("반도체", "Broadcom", "구글 TPU 같은 맞춤형 AI 칩·네트워크 칩, VMware 소프트웨어"),
    "QCOM": ("반도체", "Qualcomm", "스마트폰 칩(스냅드래곤)·통신 특허, PC·차량·AI 칩으로 확장"),
    "INTC": ("반도체", "Intel", "PC·서버 CPU, 위탁생산(파운드리) 재건 중"),
    "ARM": ("반도체", "Arm", "스마트폰·서버 CPU 설계도(IP) 라이선스, 소프트뱅크 계열"),
    "MRVL": ("반도체", "Marvell", "데이터센터 맞춤형 AI 칩·광통신용 신호처리 칩"),
    "TXN": ("반도체", "Texas Instruments", "아날로그·임베디드 칩 1위 — 산업·자동차"),
    "ADI": ("반도체", "Analog Devices", "고성능 아날로그·혼합신호 칩 — 산업·자동차·통신"),
    "ON": ("반도체", "onsemi|ON Semiconductor", "전력 반도체(SiC)·이미지 센서 — 전기차·산업"),
    "NXPI": ("반도체", "NXP", "차량용 반도체 상위권 — 마이컨·레이더·NFC"),
    "MCHP": ("반도체", "Microchip", "마이크로컨트롤러·아날로그 칩 — 산업·자동차"),
    "MPWR": ("반도체", "Monolithic Power", "전력 관리 칩 — AI 서버 GPU 전원"),
    "CRDO": ("반도체", "Credo", "AI 데이터센터 고속 연결(액티브 구리 케이블·SerDes)"),
    "ALAB": ("반도체", "Astera Labs|Astera", "AI 서버 안 연결 칩(PCIe·CXL 리타이머·스위치)"),
    "CBRS": ("반도체", "Cerebras", "웨이퍼 크기 AI 칩과 AI 추론 클라우드"),
    "MTSI": ("반도체", "MACOM", "광통신·무선(RF) 아날로그 칩 — 데이터센터·방산"),
    "SMTC": ("반도체", "Semtech", "데이터센터 광연결 칩·LoRa 사물인터넷"),
    "TSEM": ("반도체", "Tower Semiconductor|Tower", "특수 공정 위탁생산 — 실리콘 포토닉스·아날로그"),
    "NVTS": ("반도체", "Navitas", "질화갈륨(GaN)·SiC 전력 반도체 — AI 데이터센터 800V 전원"),
    "SWKS": ("반도체", "Skyworks", "스마트폰 무선(RF) 칩 — 애플 비중 큼"),
    "LSCC": ("반도체", "Lattice", "저전력 FPGA(프로그래머블 칩)"),
    # 메모리·저장장치
    "MU": ("메모리·저장장치", "Micron", "D램·HBM·낸드 메모리 — AI 서버 메모리"),
    "SNDK": ("메모리·저장장치", "Sandisk|SanDisk", "낸드 플래시·SSD — 웨스턴디지털에서 분사"),
    "WDC": ("메모리·저장장치", "Western Digital", "데이터센터용 대용량 하드디스크(HDD)"),
    "STX": ("메모리·저장장치", "Seagate", "대용량 하드디스크(HDD) — 클라우드 저장"),
    "SKHY": ("메모리·저장장치", "SK hynix|Hynix", "SK하이닉스 미국 예탁증서 — HBM 1위 메모리"),
    "NTAP": ("메모리·저장장치", "NetApp", "기업용 스토리지·데이터 관리"),
    # 반도체 장비·소재
    "AMAT": ("반도체 장비·소재", "Applied Materials", "반도체 장비 1위 — 증착·식각 등 전공정"),
    "LRCX": ("반도체 장비·소재", "Lam Research|Lam", "식각·증착 장비 — 메모리 투자 수혜"),
    "KLAC": ("반도체 장비·소재", "KLA", "반도체 검사·계측 장비 1위"),
    "ASML": ("반도체 장비·소재", "ASML", "EUV 노광장비 독점 — 네덜란드"),
    "TER": ("반도체 장비·소재", "Teradyne", "반도체·AI 칩 테스트 장비, 협동 로봇"),
    "ENTG": ("반도체 장비·소재", "Entegris", "반도체 공정 소재·필터·소모품"),
    "MKSI": ("반도체 장비·소재", "MKS", "반도체 장비용 전원·진공·레이저 부품"),
    "AXTI": ("반도체 장비·소재", "AXT", "인화인듐(InP)·갈륨비소 기판 — 광통신 칩 소재"),
    # 광통신·네트워크
    "LITE": ("광통신·네트워크", "Lumentum", "AI 데이터센터 광모듈·레이저 칩"),
    "AAOI": ("광통신·네트워크", "Applied Optoelectronics|Applied Opto", "데이터센터 광트랜시버 — 아마존 등 고객"),
    "CSCO": ("광통신·네트워크", "Cisco", "네트워크 장비 1위 — 스위치·라우터·보안"),
    "POET": ("광통신·네트워크", "POET", "광 인터포저 — 광통신 부품을 칩 하나에 집적"),
    "FFIV": ("광통신·네트워크", "F5", "앱 전송·보안(로드밸런서·웹 방화벽)"),
    # AI 데이터센터
    "CRWV": ("AI 데이터센터", "CoreWeave", "GPU 클라우드(네오클라우드) — 마이크로소프트·오픈AI 고객"),
    "NBIS": ("AI 데이터센터", "Nebius", "AI GPU 클라우드 — 옛 얀덱스 해외 사업"),
    "IREN": ("AI 데이터센터", "IREN", "비트코인 채굴에서 AI GPU 클라우드로 전환"),
    "APLD": ("AI 데이터센터", "Applied Digital", "AI 데이터센터 임대 — 채굴 호스팅 출신"),
    "WULF": ("AI 데이터센터", "TeraWulf", "비트코인 채굴에서 AI 데이터센터 임대로 전환"),
    "CIFR": ("AI 데이터센터", "Cipher", "비트코인 채굴에서 AI 데이터센터 임대로 전환"),
    "HUT": ("AI 데이터센터", "Hut 8", "비트코인 채굴·전력 인프라 → AI 데이터센터"),
    "SMCI": ("AI 데이터센터", "Super Micro|Supermicro", "AI 서버 조립·수랭 랙 — 엔비디아 GPU 서버"),
    "FLEX": ("AI 데이터센터", "Flex", "위탁 생산(EMS) — 데이터센터 전원·냉각 장비"),
    "EQIX": ("AI 데이터센터", "Equinix", "데이터센터 리츠 1위 — 서버 임대·연결"),
    # 빅테크·AI
    "AAPL": ("빅테크·AI", "Apple|iPhone", "아이폰·맥과 앱스토어 등 서비스"),
    "MSFT": ("빅테크·AI", "Microsoft|Azure", "윈도·오피스·애저 클라우드, 오픈AI 지분"),
    "AMZN": ("빅테크·AI", "Amazon|AWS", "온라인 쇼핑·AWS 클라우드·광고"),
    "GOOGL": ("빅테크·AI", "Alphabet|Google|YouTube|Waymo|Gemini", "구글 검색·유튜브·클라우드, 제미나이·TPU"),
    "GOOG": ("빅테크·AI", "Alphabet|Google|YouTube|Waymo|Gemini", "구글 검색·유튜브·클라우드, 제미나이·TPU(C주)"),
    "META": ("빅테크·AI", "Meta|Facebook|Instagram|WhatsApp", "페이스북·인스타그램 광고, AI·스마트 안경 투자"),
    "ANT": ("빅테크·AI", "Anthropic|Claude", "AI 모델 클로드 개발사"),
    # 소프트웨어
    "PLTR": ("소프트웨어", "Palantir", "정부·기업 데이터 분석과 AI 플랫폼(AIP)"),
    "APP": ("소프트웨어", "AppLovin", "모바일·전자상거래 광고 AI 플랫폼"),
    "ADBE": ("소프트웨어", "Adobe", "포토샵·PDF 등 창작·문서 소프트웨어"),
    "INTU": ("소프트웨어", "Intuit|TurboTax|QuickBooks", "세무(터보택스)·회계(퀵북스) 소프트웨어"),
    "DDOG": ("소프트웨어", "Datadog", "클라우드 모니터링 소프트웨어"),
    "MDB": ("소프트웨어", "MongoDB", "문서형 데이터베이스 — 클라우드 아틀라스"),
    "WDAY": ("소프트웨어", "Workday", "인사·재무 클라우드 소프트웨어"),
    "TEAM": ("소프트웨어", "Atlassian|Jira", "협업 소프트웨어(지라·컨플루언스)"),
    "SNPS": ("소프트웨어", "Synopsys", "반도체 설계 소프트웨어(EDA) 1위"),
    "CDNS": ("소프트웨어", "Cadence", "반도체 설계 소프트웨어(EDA)·시뮬레이션"),
    "ADSK": ("소프트웨어", "Autodesk", "설계 소프트웨어(오토캐드) — 건설·제조"),
    "PTC": ("소프트웨어", "PTC", "제조 설계·제품 수명주기 소프트웨어"),
    "ROP": ("소프트웨어", "Roper", "업종 특화 소프트웨어를 사 모으는 지주사"),
    "ZM": ("소프트웨어", "Zoom", "화상회의·업무 협업 소프트웨어"),
    "CTSH": ("소프트웨어", "Cognizant", "IT 아웃소싱·컨설팅"),
    "VRSK": ("소프트웨어", "Verisk", "보험 데이터·위험 분석"),
    # 사이버보안
    "PANW": ("사이버보안", "Palo Alto Networks|Palo Alto", "보안 1위권 — 방화벽·클라우드·AI 보안"),
    "CRWD": ("사이버보안", "CrowdStrike", "단말(엔드포인트) 보안 클라우드"),
    "FTNT": ("사이버보안", "Fortinet", "방화벽 장비·보안 네트워크"),
    "ZS": ("사이버보안", "Zscaler", "클라우드 보안 게이트웨이(제로 트러스트)"),
    "OKTA": ("사이버보안", "Okta", "로그인·신원 인증 보안"),
    "AKAM": ("사이버보안", "Akamai", "콘텐츠 전송망(CDN)·보안·엣지 클라우드"),
    "NTSK": ("사이버보안", "Netskope", "클라우드 보안(SASE) — 2025 상장"),
    # 금융·핀테크
    "HOOD": ("금융·핀테크", "Robinhood", "개인 투자 앱 — 주식·코인·예측시장"),
    "SOFI": ("금융·핀테크", "SoFi", "온라인 은행·대출·투자 앱"),
    "PYPL": ("금융·핀테크", "PayPal|Venmo", "온라인 결제(페이팔·벤모)"),
    "FISV": ("금융·핀테크", "Fiserv|Clover", "결제 처리·은행 IT(클로버 가맹점 단말)"),
    "IBKR": ("금융·핀테크", "Interactive Brokers", "글로벌 온라인 증권사"),
    "CME": ("금융·핀테크", "CME", "선물·옵션 거래소 1위"),
    "NDAQ": ("금융·핀테크", "Nasdaq", "나스닥 거래소·금융 소프트웨어"),
    "HBAN": ("금융·핀테크", "Huntington", "미국 중서부 지역 은행"),
    # 코인·비트코인
    "COIN": ("코인·비트코인", "Coinbase", "미국 최대 코인 거래소"),
    "MSTR": ("코인·비트코인", "Strategy|MicroStrategy|Saylor", "비트코인을 대량 보유한 회사(비트코인 대리 투자)"),
    "MARA": ("코인·비트코인", "MARA|Marathon", "비트코인 채굴 대형사"),
    "RIOT": ("코인·비트코인", "Riot", "비트코인 채굴 — 데이터센터 전환 추진"),
    # 우주·항공·방산
    "RKLB": ("우주·항공·방산", "Rocket Lab", "소형 로켓 발사·위성 부품, 중형 로켓 뉴트론 개발"),
    "ASTS": ("우주·항공·방산", "AST SpaceMobile", "스마트폰과 바로 연결되는 위성 통신망"),
    "SPCX": ("우주·항공·방산", "SpaceX|Starlink|Starship", "로켓 발사(팰컨·스타십)와 스타링크 위성 인터넷"),
    "HONA": ("우주·항공·방산", "Honeywell", "항공기 엔진·항전 장비 — 하니웰에서 분사"),
    "AXON": ("우주·항공·방산", "Axon", "테이저·바디캠·경찰 소프트웨어, 드론 대응"),
    "ONDS": ("우주·항공·방산", "Ondas", "군·치안용 드론과 철도 무선망"),
    # 양자컴퓨팅
    "RGTI": ("양자컴퓨팅", "Rigetti", "초전도 방식 양자컴퓨터"),
    "QBTS": ("양자컴퓨팅", "D-Wave", "양자 어닐링 컴퓨터·클라우드"),
    # 자동차
    "TSLA": ("자동차", "Tesla|Musk", "전기차·자율주행 로보택시·에너지 저장, 로봇 옵티머스"),
    "GM": ("자동차", "General Motors|GM", "미국 1위 자동차 — 픽업·SUV·전기차"),
    "RIVN": ("자동차", "Rivian", "전기 픽업·SUV, 폭스바겐 합작"),
    "PCAR": ("자동차", "PACCAR", "대형 트럭(켄워스·피터빌트)"),
    # 인터넷·커머스
    "DASH": ("인터넷·커머스", "DoorDash", "음식 배달 플랫폼 1위"),
    "MELI": ("인터넷·커머스", "MercadoLibre|Mercado", "중남미 온라인 쇼핑·핀테크"),
    "PDD": ("인터넷·커머스", "PDD|Temu|Pinduoduo", "중국 핀둬둬·해외 테무 쇼핑"),
    "EBAY": ("인터넷·커머스", "eBay", "온라인 중고·경매 장터"),
    "SHOP": ("인터넷·커머스", "Shopify", "온라인 상점 구축 플랫폼"),
    # 여행·항공
    "AAL": ("여행·항공", "American Airlines", "미국 대형 항공사"),
    "UAL": ("여행·항공", "United Airlines|United", "미국 대형 항공사 — 국제선 강점"),
    "MAR": ("여행·항공", "Marriott", "호텔 체인 1위"),
    "HLT": ("여행·항공", "Hilton", "호텔 체인"),
    "BKNG": ("여행·항공", "Booking|Priceline", "온라인 여행 예약(부킹닷컴)"),
    "ABNB": ("여행·항공", "Airbnb", "숙박 공유 플랫폼"),
    "EXPE": ("여행·항공", "Expedia", "온라인 여행 예약"),
    # 미디어·통신
    "NFLX": ("미디어·통신", "Netflix", "동영상 스트리밍 1위"),
    "CMCSA": ("미디어·통신", "Comcast|NBCUniversal|Peacock", "케이블·인터넷과 NBC 방송·유니버설"),
    "TMUS": ("미디어·통신", "T-Mobile", "미국 2위 이동통신"),
    "CHTR": ("미디어·통신", "Charter|Spectrum", "케이블 TV·인터넷(스펙트럼)"),
    "FOXA": ("미디어·통신", "Fox", "폭스 뉴스·스포츠 방송"),
    "TTWO": ("미디어·통신", "Take-Two|Rockstar|GTA", "GTA·NBA 2K 게임사"),
    "ECHO": ("미디어·통신", "EchoStar|Boost|Dish", "위성·무선통신(디시·부스트), 주파수 매각 대가로 SpaceX 지분 보유"),
    # 소비재·유통
    "WMT": ("소비재·유통", "Walmart", "미국 최대 유통(매장·온라인)"),
    "COST": ("소비재·유통", "Costco", "회원제 창고형 할인점"),
    "PEP": ("소비재·유통", "PepsiCo|Pepsi", "음료·스낵(펩시·레이즈)"),
    "MDLZ": ("소비재·유통", "Mondelez", "과자(오레오)·초콜릿"),
    "KDP": ("소비재·유통", "Keurig|Dr Pepper", "음료·커피 캡슐"),
    "MNST": ("소비재·유통", "Monster", "에너지 음료"),
    "KMB": ("소비재·유통", "Kimberly-Clark", "생활용품(하기스·크리넥스)"),
    "ROST": ("소비재·유통", "Ross", "할인 의류 매장"),
    "ORLY": ("소비재·유통", "O'Reilly|O’Reilly", "자동차 부품 소매"),
    "LULU": ("소비재·유통", "lululemon", "운동복 브랜드"),
    "SBUX": ("소비재·유통", "Starbucks", "커피 체인"),
    "ULTA": ("소비재·유통", "Ulta", "화장품 매장 체인"),
    "TSCO": ("소비재·유통", "Tractor Supply", "농촌·반려동물 용품 매장"),
    "DLTR": ("소비재·유통", "Dollar Tree", "저가 생활용품 매장"),
    "CASY": ("소비재·유통", "Casey", "편의점·주유소 체인"),
    "HAS": ("소비재·유통", "Hasbro", "장난감·보드게임·매직 카드"),
    # 바이오·헬스케어
    "GILD": ("바이오·헬스케어", "Gilead", "HIV·간염 치료제, HIV 예방 주사"),
    "AMGN": ("바이오·헬스케어", "Amgen", "대형 바이오 — 비만 신약 개발"),
    "VRTX": ("바이오·헬스케어", "Vertex", "낭포성섬유증 치료제·비마약 진통제"),
    "REGN": ("바이오·헬스케어", "Regeneron", "안과 주사(아일리아)·듀피젠트"),
    "MRNA": ("바이오·헬스케어", "Moderna", "mRNA 백신(코로나·독감)·암 백신"),
    "ISRG": ("바이오·헬스케어", "Intuitive|da Vinci", "수술 로봇 다빈치"),
    "NTRA": ("바이오·헬스케어", "Natera", "혈액 DNA 검사(산전·암 재발)"),
    "ILMN": ("바이오·헬스케어", "Illumina", "유전체 분석 장비(시퀀서)"),
    "INSM": ("바이오·헬스케어", "Insmed", "희귀 폐질환 치료제"),
    "TWST": ("바이오·헬스케어", "Twist", "합성 DNA 제조"),
    "TEM": ("바이오·헬스케어", "Tempus", "AI 기반 유전체 검사·임상 데이터"),
    "UTHR": ("바이오·헬스케어", "United Therapeutics", "폐동맥고혈압 치료제·이종 장기이식"),
    "ALNY": ("바이오·헬스케어", "Alnylam", "RNAi 치료제 — 심근병증 약 앰부트라"),
    "RVMD": ("바이오·헬스케어", "Revolution Medicines", "RAS 표적 항암제(췌장암)"),
    "ARGX": ("바이오·헬스케어", "argenx", "자가면역 치료제 비브가트"),
    "BIIB": ("바이오·헬스케어", "Biogen", "다발성경화증·알츠하이머 치료제"),
    "DXCM": ("바이오·헬스케어", "DexCom|Dexcom", "연속 혈당 측정기"),
    "IDXX": ("바이오·헬스케어", "IDEXX", "동물 진단 검사"),
    "GH": ("바이오·헬스케어", "Guardant", "혈액 암 검사(액체 생검)"),
    "ROIV": ("바이오·헬스케어", "Roivant", "바이오 자회사 지주 — 자가면역 신약"),
    "MDLN": ("바이오·헬스케어", "Medline", "의료 소모품 제조·유통"),
    # 전력·에너지
    "CEG": ("전력·에너지", "Constellation", "미국 최대 원전 운영 — 빅테크 전력 계약"),
    "AEP": ("전력·에너지", "American Electric Power|AEP", "대형 전력회사 — 데이터센터 송전"),
    "XEL": ("전력·에너지", "Xcel", "중서부 전력회사"),
    "FSLR": ("전력·에너지", "First Solar", "미국 태양광 패널 제조"),
    "ENPH": ("전력·에너지", "Enphase", "태양광 인버터·가정용 배터리"),
    "BKR": ("전력·에너지", "Baker Hughes", "석유·가스 장비, LNG·가스 터빈"),
    "FANG": ("전력·에너지", "Diamondback", "퍼미안 셰일 원유 생산"),
    "EXC": ("전력·에너지", "Exelon", "송배전 전력회사"),
    "TLN": ("전력·에너지", "Talen", "원전·가스 발전 — 아마존 전력 계약"),
    # 산업·서비스
    "HON": ("산업·서비스", "Honeywell", "산업 자동화·빌딩 제어(항공우주 분사 뒤)"),
    "LIN": ("산업·서비스", "Linde", "산업용 가스 1위"),
    "CSX": ("산업·서비스", "CSX", "미국 동부 화물 철도"),
    "CTAS": ("산업·서비스", "Cintas", "작업복 대여·시설 관리"),
    "STRL": ("산업·서비스", "Sterling", "데이터센터 부지 토목 공사"),
    "FAST": ("산업·서비스", "Fastenal", "산업용 부품 유통"),
    "CPRT": ("산업·서비스", "Copart", "온라인 중고차·사고차 경매"),
    "ODFL": ("산업·서비스", "Old Dominion", "트럭 화물 운송"),
    "ADP": ("산업·서비스", "ADP|Automatic Data Processing", "급여·인사 아웃소싱"),
}


def company_profile(symbol):
    """(업종, 영문 이름, 별칭 튜플, 한 줄 설명) 또는 None. 표시용(나스닥 가속 탭)."""
    row = COMPANY_PROFILES.get(symbol)
    if row is None:
        return None
    group, names, desc = row
    name, *aliases = names.split("|")
    return group, name, tuple([name, *aliases]), desc


# 미국 업종 ETF 관찰 전용. 펀드 보유 주식의 SECTOR_MAP이나 매매 규칙에 합치지 않는다.
# Select Sector SPDR → 표시 이름과 ETFIQ의 유사 분류. 순설정은 개별 SPDR가 아닌 분류 합계다.
ROTATION_SECTORS = {
    "XLC": ("통신서비스", "sector-communications"),
    "XLY": ("경기소비재", "sector-consumer-cyclical"),
    "XLP": ("필수소비재", "sector-consumer-defensive"),
    "XLE": ("에너지", "sector-energy"),
    "XLF": ("금융", "sector-financial"),
    "XLV": ("헬스케어", "sector-health"),
    "XLI": ("산업재", "sector-industrials"),
    "XLB": ("소재", "sector-materials"),
    "XLRE": ("부동산", "sector-real-estate"),
    "XLK": ("정보기술", "sector-technology"),
    "XLU": ("유틸리티", "sector-utilities"),
}

ROTATION_INDUSTRIES = {
    "XAR": "항공우주·방산", "KBE": "은행", "XBI": "바이오", "KCE": "자본시장",
    "XHE": "의료장비", "XHS": "의료서비스", "XHB": "주택건설", "KIE": "보험",
    "XME": "금속·광업", "XES": "유전 장비·서비스", "XOP": "석유·가스 탐사·생산",
    "XPH": "제약", "KRE": "지방은행", "XRT": "소매", "XSD": "반도체",
    "XSW": "소프트웨어·서비스", "XTL": "통신", "XTN": "운송",
}

# ETFIQ categories.json의 deskSegment 표기. 새 테마는 번역이 없어도 원래 코드로 노출한다.
ROTATION_THEMES = {
    "agriculture": "농업", "ai": "인공지능", "ai-infra": "AI 인프라·칩",
    "ai-labs": "AI 연구소·단일기업", "beauty": "뷰티·생활용품", "biotech": "바이오",
    "blockchain": "블록체인·가상자산 기업", "cannabis": "대마", "clean-energy": "청정에너지",
    "cloud": "클라우드·소프트웨어", "coal": "석탄", "cooling": "냉각·열관리", "copper": "구리",
    "cyber": "사이버보안", "defense": "방산", "digital-infra": "디지털 인프라·데이터센터",
    "electrification": "전력망·전기화", "energy-security": "에너지 안보·핵심기술",
    "energy-transition": "에너지 전환·탈탄소", "entertainment": "스트리밍·공연",
    "ev": "전기차·배터리", "fintech": "핀테크·전자결제", "gaming": "게임·베팅",
    "genomics": "유전체·유전자 편집", "gold": "금광", "health-innovation": "의료 혁신·GLP-1",
    "humanoid": "휴머노이드", "infrastructure": "인프라", "innovation": "혁신·메가트렌드",
    "internet": "인터넷·전자상거래", "lithium": "리튬·배터리 금속", "longevity": "장수·고령화",
    "memory": "메모리·저장장치", "metaverse": "메타버스·몰입 기술", "millennial": "MZ 소비",
    "miners": "광업·금속", "nanotech": "나노기술", "natural-resources": "천연자원",
    "nuclear": "원자력·우라늄", "pets": "반려동물", "photonics": "광자·광학",
    "printing": "3D 프린팅", "quantum": "양자컴퓨팅", "rare-earth": "희토류·핵심 소재",
    "reshoring": "리쇼어링·제조업", "robotics": "로봇·자동화", "semis": "반도체",
    "silver": "은광", "space": "우주", "therapeutics": "치료제·의료기기",
    "timber": "목재·임업", "tokenisation": "스테이블코인·토큰화",
    "transport": "해운·항공·물류", "travel": "여행·레저", "water": "수자원",
}
