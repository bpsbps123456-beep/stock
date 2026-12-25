"""critic_a·b·c 결과를 results/verify/critic.json 하나로 묶고 조각을 지운다. 실행 순서: critic_a → critic_b → critic_c → critic_merge"""
import json, os
V=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),"results","verify"); o={}
for k,n in (("a","분해·매도시각"),("b","선택·할인·뉴스"),("c","검정력·종이규칙·실행")):
    f=os.path.join(V,f"critic_{k}.json"); o[n]=json.load(open(f,encoding="utf-8"))
o["판정"]="약해짐"
o["제안 종이 규칙"]={"비교":"T1(겨울 23:55 매도) − 탭 규칙의 하루 차이 합(%p), 12/24 이후 새 진입일만","멈춤":"40진입일 뒤부터 합이 -15 이하이면 중단","채택":"80일 +45 이상, 120일 +40 이상, 160일 +45 이상 중 하나이고 좋은 3일을 뺀 합도 0보다 큼","끝":"160진입일까지 채택이 없으면 채택 안 함"}
json.dump(o,open(os.path.join(V,"critic.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1)
for k in "abc": os.remove(os.path.join(V,f"critic_{k}.json"))
