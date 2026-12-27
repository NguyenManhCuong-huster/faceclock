"""
Writes the Grafana dashboards of Faceclock into dashboards/ (one JSON per page).

    python deploy/monitoring/grafana/make_dashboard.py

Six pages, linked by the buttons at the top of each page:
  1. Tổng quan            the few numbers to look at first, alerts
  2. Model & dự đoán      quality in production: confidence, unknown rate, latency, served versions
  3. Chấm công            check-in decisions, per employee, training photos
  4. API & web app        requests, response time, errors
  5. Huấn luyện lại       progress, results, memory while training
  6. Tài nguyên           CPU / memory / network / health of every container

Grafana re-reads the folder every 10 s, so no restart is needed. Edit the
panels here, not in the Grafana UI (UI changes are not saved).
"""
from __future__ import annotations

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "fmf-prometheus"}
OUT = Path(__file__).parent / "dashboards"
API = 'job="fmf-api"'
PREDICT = 'job="fmf-api", handler=~"/predict.*"'
GREEN, YELLOW, RED, BLUE, GREY = "green", "#EAB839", "red", "#5794F2", "#808080"
TAG = "faceclock"


# ---------------------------------------------------------------- builders
def q(expr, legend="", ref="A", instant=False, fmt="time_series", interval=""):
    t = {"datasource": DS, "expr": expr, "legendFormat": legend or "__auto", "refId": ref,
         "range": not instant, "instant": instant, "format": fmt}
    if interval:
        t["interval"] = interval
    return t


def stat(title, targets, unit="none", desc="", mappings=None, steps=None, text_mode="auto",
         color_mode="value", decimals=None, graph=False, no_value=None):
    d = {"unit": unit, "mappings": mappings or [], "color": {"mode": "thresholds"},
         "thresholds": {"mode": "absolute", "steps": steps or [{"color": GREEN, "value": None}]}}
    if decimals is not None:
        d["decimals"] = decimals
    if no_value is not None:
        d["noValue"] = no_value
    return {"type": "stat", "title": title, "description": desc, "targets": targets,
            "fieldConfig": {"defaults": d, "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                        "colorMode": color_mode, "graphMode": "area" if graph else "none",
                        "textMode": text_mode, "justifyMode": "center", "orientation": "auto",
                        "wideLayout": True, "showPercentChange": False}}


def ts(title, targets, unit="short", desc="", stack=False, bars=False, min_=None, max_=None,
       fill=10, overrides=None, no_value=None, legend_calcs=()):
    custom = {"drawStyle": "bars" if bars else "line", "lineWidth": 2,
              "fillOpacity": 70 if bars else fill,
              "showPoints": "never" if bars else "auto",     # dots when data is sparse
              "pointSize": 6, "spanNulls": 900000,         # join gaps up to 15 min
              "lineInterpolation": "linear", "barAlignment": 0,
              "stacking": {"mode": "normal" if stack else "none", "group": "A"},
              "axisSoftMin": 0, "axisBorderShow": False, "gradientMode": "opacity" if fill else "none"}
    d = {"unit": unit, "custom": custom, "color": {"mode": "palette-classic"}}
    if min_ is not None:
        d["min"] = min_
    if max_ is not None:
        d["max"] = max_
    if no_value is not None:
        d["noValue"] = no_value
    return {"type": "timeseries", "title": title, "description": desc, "targets": targets,
            "fieldConfig": {"defaults": d, "overrides": overrides or []},
            "options": {"legend": {"displayMode": "table" if legend_calcs else "list",
                                   "placement": "bottom", "showLegend": True,
                                   "calcs": list(legend_calcs)},
                        "tooltip": {"mode": "multi", "sort": "desc"}}}


def bargauge(title, targets, unit="short", desc="", steps=None, no_value=None, max_=None):
    d = {"unit": unit, "min": 0, "color": {"mode": "thresholds"},
         "thresholds": {"mode": "absolute", "steps": steps or [{"color": BLUE, "value": None}]}}
    if no_value is not None:
        d["noValue"] = no_value
    if max_ is not None:
        d["max"] = max_
    return {"type": "bargauge", "title": title, "description": desc, "targets": targets,
            "fieldConfig": {"defaults": d, "overrides": []},
            "options": {"orientation": "horizontal", "displayMode": "gradient", "showUnfilled": True,
                        "valueMode": "color", "namePlacement": "left", "sizing": "auto",
                        "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}}


def table(title, targets, desc="", transformations=None, overrides=None, no_value=None):
    d = {"custom": {"align": "auto", "cellOptions": {"type": "auto"}}}
    if no_value is not None:
        d["noValue"] = no_value
    return {"type": "table", "title": title, "description": desc, "targets": targets,
            "fieldConfig": {"defaults": d, "overrides": overrides or []},
            "options": {"showHeader": True, "cellHeight": "md", "footer": {"show": False}},
            "transformations": transformations or []}


def heatmap(title, expr, desc="", unit="percentunit"):
    return {"type": "heatmap", "title": title, "description": desc,
            "targets": [q(expr, "{{le}}", fmt="heatmap", interval="1m")],
            "fieldConfig": {"defaults": {}, "overrides": []},
            "options": {"calculate": False, "yAxis": {"unit": unit, "axisPlacement": "left"},
                        "cellGap": 2, "color": {"mode": "scheme", "scheme": "Oranges", "steps": 64,
                                                "exponent": 0.5, "fill": "dark-orange", "reverse": False},
                        "filterValues": {"le": 1e-9}, "rowsFrame": {"layout": "auto"},
                        "tooltip": {"mode": "single", "yHistogram": True, "showColorScale": False},
                        "legend": {"show": True}, "cellValues": {"unit": "short"},
                        "yAxisReverse": False, "exemplars": {"color": "orange"}}}


class Page:
    """Panels laid out left to right in rows; add(panel, width, height)."""

    def __init__(self, uid, title, desc):
        self.uid, self.title, self.desc = uid, title, desc
        self.panels, self.x, self.y, self.row_h, self.n = [], 0, 0, 0, 0

    def add(self, p, w, h):
        if self.x + w > 24:
            self.newline()
        self.n += 1
        p.update(id=self.n, datasource=DS, gridPos={"h": h, "w": w, "x": self.x, "y": self.y})
        self.panels.append(p)
        self.x += w
        self.row_h = max(self.row_h, h)
        return self

    def newline(self):
        if self.x:
            self.y += self.row_h
        self.x, self.row_h = 0, 0

    def json(self, variables=()):
        return {
            "uid": self.uid, "title": self.title, "description": self.desc, "tags": [TAG],
            "timezone": "browser", "editable": False, "graphTooltip": 1, "refresh": "15s",
            "time": {"from": "now-1h", "to": "now"}, "schemaVersion": 39, "version": 1,
            "links": [{"type": "dashboards", "tags": [TAG], "asDropdown": False, "includeVars": False,
                       "keepTime": True, "title": "Trang", "icon": "external link", "targetBlank": False}],
            "annotations": {"list": ANNOTATIONS}, "templating": {"list": list(variables)},
            "panels": self.panels}


ANNOTATIONS = [
    {"builtIn": 1, "datasource": {"type": "grafana", "uid": "-- Grafana --"}, "enable": True, "hide": True,
     "iconColor": "rgba(0, 211, 255, 1)", "name": "Annotations & Alerts", "type": "dashboard"},
    {"datasource": DS, "enable": True, "iconColor": "orange", "name": "Đang huấn luyện",
     "expr": "max(fmf_training_running) == 1", "step": "60s", "titleFormat": "Đang huấn luyện"},
    {"datasource": DS, "enable": True, "iconColor": "#1F60C4", "name": "Deploy / đổi màu",
     "expr": f'changes(max by (color) (up{{{API}}})[2m:15s]) > 0', "step": "60s",
     "titleFormat": "Deploy: {{color}}"},
]


def fixed_colors(pairs):
    return [{"matcher": {"id": "byName", "options": n},
             "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]} for n, c in pairs]


# reusable panels -------------------------------------------------------------
def p_color():
    return stat("Màu đang phục vụ", [q(f'max by (color) (up{{{API}}}) == 1', "{{color}}", instant=True)],
                text_mode="name", color_mode="background", steps=[{"color": "#1F60C4", "value": None}],
                desc="Blue-green: màu có Model API đang trả lời. Trong lúc deploy cả hai màu cùng hiện.",
                no_value="không màu nào")


def p_p95():
    return stat("p95 thời gian /predict",
                [q(f"histogram_quantile(0.95, sum by (le) (rate(fmf_http_request_duration_seconds_bucket{{{PREDICT}}}[5m])))")],
                unit="s", graph=True, no_value="chưa có request",
                desc="95% request dự đoán nhanh hơn mức này (gồm phát hiện khuôn mặt).",
                steps=[{"color": GREEN, "value": None}, {"color": YELLOW, "value": 0.5}, {"color": RED, "value": 1}])


def p_vm_mem():
    return ts("RAM máy Docker", [
        q("node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes", "đang dùng"),
        q("node_memory_MemTotal_bytes", "tổng", "B")], unit="bytes", fill=25,
        desc="Toàn bộ VM của Docker Desktop. Chạm vạch đỏ = kernel kill tiến trình (OOM, exit 137).",
        overrides=[{"matcher": {"id": "byName", "options": "tổng"},
                    "properties": [{"id": "custom.fillOpacity", "value": 0},
                                   {"id": "color", "value": {"mode": "fixed", "fixedColor": RED}},
                                   {"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}},
                                   {"id": "custom.showPoints", "value": "never"}]},
                   {"matcher": {"id": "byName", "options": "đang dùng"},
                    "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": GREEN}},
                                   {"id": "custom.showPoints", "value": "never"}]}])


def p_scans():
    return ts("Lượt quét khuôn mặt mỗi phút", [
        q('sum(increase(fmf_frames_total{face="yes"}[$__interval]))', "thấy mặt", interval="1m"),
        q('sum(increase(fmf_frames_total{face="no"}[$__interval]))', "không thấy mặt", "B", interval="1m")],
        bars=True, stack=True, unit="short", desc="Số ảnh gửi tới API mỗi phút.",
        overrides=fixed_colors((("thấy mặt", GREEN), ("không thấy mặt", GREY))), no_value="chưa có lượt quét")


def p_alerts():
    return table("Cảnh báo đang bật", [q('ALERTS{alertstate="firing"}', instant=True, fmt="table")],
                 desc="Luật trong deploy/monitoring/alerts.yml (xem thêm http://127.0.0.1:9090/alerts).",
                 no_value="Không có cảnh báo - hệ thống bình thường",
                 transformations=[{"id": "organize", "options": {
                     "excludeByName": {"Time": True, "Value": True, "__name__": True, "alertstate": True,
                                       "instance": True, "job": True, "color": True, "project": True},
                     "renameByName": {"alertname": "Cảnh báo", "severity": "Mức", "name": "Container",
                                      "model": "Model"}}}])


pages: list[tuple[Page, list]] = []

# ================================================================ 1. overview
pg = Page("faceclock-overview", "Faceclock · 1. Tổng quan", "Các con số cần xem đầu tiên")
pg.add(p_color(), 6, 5)
pg.add(stat("Model đang phục vụ", [q("max(fmf_models_loaded)", instant=True)], no_value="API không trả lời",
            desc="3 model huấn luyện + sface_match.",
            steps=[{"color": RED, "value": None}, {"color": YELLOW, "value": 1}, {"color": GREEN, "value": 4}]), 6, 5)
pg.add(stat("Request/s tới API", [q(f"sum(rate(fmf_http_requests_total{{{API}}}[5m]))")], unit="reqps",
            decimals=2, graph=True), 6, 5)
pg.add(p_p95(), 6, 5)
pg.add(stat("Lượt chấm công (khoảng đang xem)",
            [q("sum(increase(fmf_checkins_recorded_total[$__range])) or vector(0)", instant=True)], decimals=0,
            steps=[{"color": BLUE, "value": None}]), 6, 5)
pg.add(stat("Huấn luyện", [q("max(fmf_training_running)", instant=True)], color_mode="background",
            no_value="trainer không trả lời",
            mappings=[{"type": "value", "options": {"0": {"text": "Rảnh", "color": GREY},
                                                    "1": {"text": "Đang chạy", "color": "orange"}}}]), 6, 5)
pg.add(stat("Nhân viên", [q("max(fmf_employees)", instant=True)], steps=[{"color": BLUE, "value": None}]), 6, 5)
pg.add(stat("Cảnh báo đang bật", [q('count(ALERTS{alertstate="firing"}) or vector(0)', instant=True)],
            color_mode="background", steps=[{"color": GREEN, "value": None}, {"color": RED, "value": 1}]), 6, 5)
pg.add(p_scans(), 12, 9)
pg.add(p_vm_mem(), 12, 9)
pg.add(p_alerts(), 24, 6)
pages.append((pg, []))

# ================================================================ 2. model quality
MODEL_VAR = {"name": "model", "label": "Model", "type": "query", "datasource": DS,
             "query": {"query": "label_values(fmf_prediction_confidence_count, model)", "refId": "v"},
             "definition": "label_values(fmf_prediction_confidence_count, model)",
             "includeAll": True, "multi": True, "allValue": ".*", "refresh": 2, "sort": 1,
             "current": {"selected": True, "text": ["All"], "value": ["$__all"]}}
M = 'model=~"$model"'
pg = Page("faceclock-model", "Faceclock · 2. Model & dự đoán",
          "Chất lượng model lúc vận hành: không có nhãn thật, nên theo dõi độ tin cậy và tỉ lệ unknown")
pg.add(table("Model đang phục vụ (@champion trong MLflow)", [
    q("max by (model, version) (fmf_model_info)", ref="A", instant=True, fmt="table"),
    q("max by (model) (fmf_model_test_f1)", ref="B", instant=True, fmt="table"),
    q("max by (model) (fmf_model_test_accuracy)", ref="C", instant=True, fmt="table")],
    desc="Phiên bản trong registry và điểm trên tập test lúc đăng ký. sface_match không huấn luyện "
         "(phiên bản = số ảnh trong thư viện khuôn mặt).",
    transformations=[{"id": "merge", "options": {}},
                     {"id": "organize", "options": {
                         "excludeByName": {"Time": True, "Value #A": True},
                         "renameByName": {"model": "Model", "version": "Phiên bản",
                                          "Value #B": "F1 test", "Value #C": "Accuracy test"},
                         "indexByName": {"model": 0, "version": 1, "Value #B": 2, "Value #C": 3}}}],
    overrides=[{"matcher": {"id": "byRegexp", "options": "F1 test|Accuracy test"},
                "properties": [{"id": "unit", "value": "percentunit"}, {"id": "decimals", "value": 1},
                               {"id": "mappings", "value": [{"type": "special", "options": {
                                   "match": "null+nan", "result": {"text": "—", "color": "transparent"}}}]},
                               {"id": "custom.cellOptions", "value": {"type": "color-background", "mode": "basic"}},
                               {"id": "thresholds", "value": {"mode": "absolute", "steps": [
                                   {"color": RED, "value": None}, {"color": YELLOW, "value": 0.8},
                                   {"color": GREEN, "value": 0.9}]}}]}]), 12, 8)
pg.add(ts("Dự đoán mỗi phút theo model", [q(f"sum by (model) (increase(fmf_predictions_total{{{M}}}[$__interval]))",
                                           "{{model}}", interval="1m")], bars=True, stack=True, no_value="chưa có dự đoán",
          desc="Cột xếp chồng: mỗi màu là một model (mỗi ảnh được cả 4 model dự đoán)."), 12, 8)
pg.add(ts("Độ tin cậy trung bình (cửa sổ 15 phút)",
          [q(f"sum by (model) (rate(fmf_prediction_confidence_sum{{{M}}}[15m])) / "
             f"sum by (model) (rate(fmf_prediction_confidence_count{{{M}}}[15m]))", "{{model}}")],
          unit="percentunit", min_=0, max_=1, fill=0, no_value="chưa có dự đoán",
          desc="Xác suất lớp cao nhất (sface_match: độ tương đồng cosine). Giảm dần theo thời gian = dữ liệu "
               "thực tế lệch khỏi dữ liệu huấn luyện (data drift)."), 12, 9)
pg.add(ts("Tỉ lệ trả 'unknown' (cửa sổ 15 phút)",
          [q(f'sum by (model) (rate(fmf_predictions_total{{label="unknown", {M}}}[15m])) / '
             f'sum by (model) (rate(fmf_predictions_total{{{M}}}[15m]))', "{{model}}")],
          unit="percentunit", min_=0, max_=1, fill=0, no_value="chưa có dự đoán",
          desc="Tăng đột ngột trong khi nhân viên vẫn chấm công = cần huấn luyện lại."), 12, 9)
pg.add(heatmap("Phân bố độ tin cậy (theo thời gian)",
               f"sum by (le) (increase(fmf_prediction_confidence_bucket{{{M}}}[$__interval]))",
               desc="Mỗi cột là một phút, màu đậm = nhiều dự đoán ở mức tin cậy đó. Chọn một model ở ô Model phía trên."),
       12, 9)
pg.add(ts("Thời gian suy luận p95 theo model",
          [q(f"histogram_quantile(0.95, sum by (le, model) (rate(fmf_model_inference_seconds_bucket{{{M}}}[5m])))",
             "{{model}}")], unit="s", fill=0, no_value="chưa có dự đoán",
          desc="Chỉ phần chạy model, không gồm phát hiện khuôn mặt."), 12, 9)
pg.add(ts("Tỉ lệ khung hình không thấy mặt (cửa sổ 15 phút)",
          [q('(sum(rate(fmf_frames_total{face="no"}[15m])) or vector(0)) / sum(rate(fmf_frames_total[15m]))',
             "không thấy mặt")], unit="percentunit", min_=0, max_=1, no_value="chưa có lượt quét",
          desc="Ảnh gửi lên mà YuNet không tìm thấy mặt: camera, ánh sáng, góc mặt."), 12, 8)
pg.add(ts("Bị đổi thành 'unknown' vì dưới ngưỡng",
          [q(f"sum by (model) (increase(fmf_predictions_below_threshold_total{{{M}}}[$__interval]))", "{{model}}",
             interval="1m")], bars=True, stack=True, no_value="chưa có",
          desc="Model đoán ra một nhân viên nhưng độ tin cậy thấp hơn ngưỡng unknown."), 12, 8)
pages.append((pg, [MODEL_VAR]))

# ================================================================ 3. attendance
pg = Page("faceclock-attendance", "Faceclock · 3. Chấm công", "Quyết định chấm công và dữ liệu nhân viên")
pg.add(ts("Quyết định chấm công mỗi phút",
          [q("sum by (status) (increase(fmf_checkin_decisions_total[$__interval]))", "{{status}}", interval="1m")],
          bars=True, stack=True, no_value="chưa có lượt quét ở chế độ chấm công",
          desc="recorded = ghi công; cooldown = đã ghi trong 10 s trước; unknown / below_threshold = chưa đủ "
               "chắc chắn; no_face = không thấy mặt.",
          overrides=fixed_colors((("recorded", GREEN), ("cooldown", "#8AB8FF"), ("unknown", "orange"),
                                  ("below_threshold", YELLOW), ("no_face", GREY), ("not_employee", RED)))), 24, 9)
pg.add(bargauge("Lượt chấm công theo nhân viên (khoảng đang xem)",
                [q("sum by (emp_id) (increase(fmf_checkins_recorded_total[$__range]))", "{{emp_id}}", instant=True)],
                no_value="chưa có lượt chấm công"), 8, 9)
pg.add(bargauge("Ảnh huấn luyện theo nhân viên", [q("max by (emp_id) (fmf_training_photos)", "{{emp_id}}", instant=True)],
                desc="Số ảnh trong raw/<mã NV>. Dưới 10 ảnh thì không chia được train/val/test.",
                steps=[{"color": RED, "value": None}, {"color": YELLOW, "value": 10}, {"color": GREEN, "value": 30}]),
       8, 9)
pg.add(stat("Tỉ lệ ghi công thành công (khoảng đang xem)",
            [q('sum(increase(fmf_checkin_decisions_total{status="recorded"}[$__range])) / '
               'sum(increase(fmf_checkin_decisions_total{status!="cooldown"}[$__range]))', instant=True)],
            unit="percentunit", decimals=0, no_value="chưa có",
            desc="recorded / mọi lượt quét chấm công (không tính cooldown).",
            steps=[{"color": GREY, "value": None}, {"color": RED, "value": 0}, {"color": YELLOW, "value": 0.5},
                   {"color": GREEN, "value": 0.8}]),
       8, 9)
pages.append((pg, []))

# ================================================================ 4. HTTP
pg = Page("faceclock-api", "Faceclock · 4. API & web app", "Lưu lượng, thời gian phản hồi, lỗi")
pg.add(p_p95(), 8, 5)
pg.add(stat("Lỗi 5xx (5 phút)", [q('sum(increase(fmf_http_requests_total{code=~"5.."}[5m])) or vector(0)', instant=True)],
            decimals=0, color_mode="background",
            steps=[{"color": GREEN, "value": None}, {"color": RED, "value": 1}]), 8, 5)
pg.add(stat("App không gọi được API (5 phút)", [q("sum(increase(fmf_api_unreachable_total[5m])) or vector(0)", instant=True)],
            decimals=0, color_mode="background",
            steps=[{"color": GREEN, "value": None}, {"color": RED, "value": 1}]), 8, 5)
pg.add(ts("Request/giây - Model API", [q(f'sum by (handler) (rate(fmf_http_requests_total{{{API}}}[$__rate_interval]))',
                                        "{{handler}}")], unit="reqps", fill=0), 12, 9)
pg.add(ts("Request/giây - web app", [q('sum by (handler) (rate(fmf_http_requests_total{job="fmf-app"}[$__rate_interval]))',
                                      "{{handler}}")], unit="reqps", fill=0), 12, 9)
pg.add(ts("Thời gian phản hồi", [
    q(f"histogram_quantile(0.5, sum by (le) (rate(fmf_http_request_duration_seconds_bucket{{{PREDICT}}}[5m])))", "API p50"),
    q(f"histogram_quantile(0.95, sum by (le) (rate(fmf_http_request_duration_seconds_bucket{{{PREDICT}}}[5m])))", "API p95", "B"),
    q('histogram_quantile(0.95, sum by (le) (rate(fmf_http_request_duration_seconds_bucket{job="fmf-app", '
      'handler="/api/predict"}[5m])))', "app p95 (người dùng thấy)", "C")],
    unit="s", fill=0, no_value="chưa có request",
    desc="API = phát hiện mặt + các model. App = thêm một bước app → API."), 12, 9)
pg.add(ts("Mã lỗi", [
    q('sum by (job, code) (rate(fmf_http_requests_total{code=~"[45].."}[$__rate_interval]))', "{{job}} {{code}}")],
    unit="reqps", fill=0, no_value="không có lỗi",
    desc="400 = file không phải ảnh, 404 = model chưa nạp, 5xx = lỗi máy chủ."), 12, 9)
pages.append((pg, []))

# ================================================================ 5. training
pg = Page("faceclock-training", "Faceclock · 5. Huấn luyện lại", "Dịch vụ huấn luyện (nút Train)")
pg.add(stat("Trạng thái", [q("max(fmf_training_running)", instant=True)], color_mode="background",
            no_value="trainer không trả lời",
            mappings=[{"type": "value", "options": {"0": {"text": "Rảnh", "color": GREY},
                                                    "1": {"text": "Đang chạy", "color": "orange"}}}]), 5, 5)
pg.add(stat("Tiến độ", [q("max(fmf_training_progress_ratio)", instant=True)], unit="percentunit", decimals=0,
            steps=[{"color": "orange", "value": None}, {"color": GREEN, "value": 1}]), 4, 5)
pg.add(stat("Đã chạy / còn lại", [q("max(fmf_training_elapsed_seconds)", "đã chạy", instant=True),
                                  q("max(fmf_training_eta_seconds)", "còn lại", "B", instant=True)],
            unit="s", text_mode="value_and_name", steps=[{"color": BLUE, "value": None}]), 5, 5)
pg.add(table("Stage đang chạy", [q("max by (stage) (fmf_training_stage_info) == 1", instant=True, fmt="table")],
             no_value="—", desc="Stage DVC đang chạy (prepare, tune@<model>, final@<model>, compare).",
             transformations=[{"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True},
                                                             "renameByName": {"stage": "Stage"}}}]), 5, 5)
pg.add(stat("Thành công gần nhất", [q("max(fmf_training_last_success_timestamp_seconds) * 1000 > 0", instant=True)],
            unit="dateTimeFromNow", steps=[{"color": BLUE, "value": None}], no_value="chưa có",
            desc="Tính từ lần khởi động gần nhất của dịch vụ huấn luyện."), 5, 5)
pg.add(table("Phiên bản dữ liệu (raw.dvc)", [q("max by (md5) (fmf_data_version_info) == 1", instant=True, fmt="table")],
             no_value="—", desc="Mã md5 của thư mục raw/ mà DVC ghi trong raw.dvc. Đổi ảnh = phiên bản mới. "
                                "Lịch sử: git log -p raw.dvc; khôi phục: git checkout <commit> raw.dvc && dvc pull.",
             transformations=[{"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True},
                                                             "renameByName": {"md5": "md5 (raw/)"}}}]), 8, 5)
pg.add(stat("Số ảnh huấn luyện", [q("max(fmf_data_raw_files)", instant=True)], steps=[{"color": BLUE, "value": None}],
            no_value="—", desc="nfiles trong raw.dvc (gồm cả unknown/)."), 4, 5)
pg.add(ts("Số ảnh theo thời gian", [q("max(fmf_data_raw_files)", "ảnh")], unit="none", fill=10,
          desc="Tăng khi thêm nhân viên / ảnh từ web app rồi huấn luyện lại."), 6, 5)
pg.add(bargauge("dvc push (khoảng đang xem)",
                [q("sum by (result) (increase(fmf_data_pushes_total[$__range]))", "{{result}}", instant=True)]), 6, 5)
pg.add(ts("Tiến độ theo thời gian", [q("max(fmf_training_progress_ratio) and max(fmf_training_running) == 1", "tiến độ")],
          unit="percentunit", min_=0, max_=1, no_value="không có lần huấn luyện nào trong khoảng này"), 12, 9)
pg.add(bargauge("Kết quả (khoảng đang xem)",
                [q("sum by (result) (increase(fmf_training_jobs_total[$__range]))", "{{result}}", instant=True)]), 12, 9)
pg.add(ts("RAM trong lúc huấn luyện", [
    q('max(fmf_container_memory_working_set_bytes{name="fmf-trainer"})', "fmf-trainer"),
    q("node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes", "cả máy Docker", "B"),
    q("node_memory_MemTotal_bytes", "giới hạn", "C")], unit="bytes", fill=15,
    desc="Vùng tô cam = đang huấn luyện. Đây là đồ thị cần xem khi huấn luyện bị kill (exit 137).",
    overrides=[{"matcher": {"id": "byName", "options": "giới hạn"},
                "properties": [{"id": "custom.fillOpacity", "value": 0},
                               {"id": "color", "value": {"mode": "fixed", "fixedColor": RED}},
                               {"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}}]}]), 12, 9)
pg.add(ts("CPU của trainer", [q('sum(rate(fmf_container_cpu_seconds_total{name="fmf-trainer"}[$__rate_interval]))',
                                "fmf-trainer")], unit="short", fill=15,
          desc="Số nhân CPU (1 = một nhân chạy hết công suất)."), 12, 9)
pages.append((pg, []))

# ================================================================ 6. resources
pg = Page("faceclock-resources", "Faceclock · 6. Tài nguyên", "CPU, bộ nhớ, mạng, healthcheck của các container fmf-*")
pg.add(ts("RAM theo container", [q("max by (name) (fmf_container_memory_working_set_bytes)", "{{name}}")],
          unit="bytes", fill=0, legend_calcs=("lastNotNull", "max"),
          desc="Bộ nhớ đang dùng, không tính page cache (giống docker stats)."), 12, 14)
pg.add(ts("CPU theo container", [q("sum by (name) (rate(fmf_container_cpu_seconds_total[$__rate_interval]))", "{{name}}")],
          unit="short", fill=0, legend_calcs=("lastNotNull", "max"),
          desc="Số nhân CPU đang dùng (1 = một nhân chạy hết công suất)."), 12, 14)
pg.add(p_vm_mem(), 12, 9)
pg.add(ts("Mạng theo container (nhận + gửi)", [
    q("sum by (name) (rate(fmf_container_network_receive_bytes_total[$__rate_interval]) + "
      "rate(fmf_container_network_transmit_bytes_total[$__rate_interval]))", "{{name}}")], unit="Bps", fill=0), 12, 9)
pg.add(table("Container", [
    q("max by (name, project) (fmf_container_running)", ref="A", instant=True, fmt="table"),
    q("max by (name, project) (fmf_container_health and on (name) (fmf_container_running == 1))",
      ref="B", instant=True, fmt="table"),
    q("max by (name, project) (fmf_container_restarts)", ref="C", instant=True, fmt="table"),
    q("max by (name, project) (fmf_container_oom_killed)", ref="D", instant=True, fmt="table"),
    q("max by (name, project) (fmf_container_memory_working_set_bytes)", ref="E", instant=True, fmt="table")],
    desc="Mọi container fmf-*. Màu cũ sau deploy được giữ ở trạng thái dừng để rollback.",
    transformations=[{"id": "merge", "options": {}},
                     {"id": "organize", "options": {
                         "excludeByName": {"Time": True},
                         "renameByName": {"name": "Container", "project": "Compose project", "Value #A": "Trạng thái",
                                          "Value #B": "Healthcheck", "Value #C": "Restart", "Value #D": "OOM kill",
                                          "Value #E": "RAM"}}},
                     {"id": "sortBy", "options": {"sort": [{"field": "Container"}]}}],
    overrides=[{"matcher": {"id": "byName", "options": "RAM"}, "properties": [{"id": "unit", "value": "bytes"}]},
               {"matcher": {"id": "byName", "options": "Trạng thái"}, "properties": [
                   {"id": "mappings", "value": [{"type": "value", "options": {
                       "1": {"text": "đang chạy", "color": GREEN}, "0": {"text": "dừng", "color": GREY}}}]},
                   {"id": "custom.cellOptions", "value": {"type": "color-text"}}]},
               {"matcher": {"id": "byName", "options": "Healthcheck"}, "properties": [
                   {"id": "mappings", "value": [{"type": "value", "options": {
                       "1": {"text": "healthy", "color": GREEN}, "0.5": {"text": "starting", "color": YELLOW},
                       "0": {"text": "unhealthy", "color": RED}, "-1": {"text": "không có", "color": GREY}}},
                       {"type": "special", "options": {"match": "null", "result": {"text": "—", "color": GREY}}}]},
                   {"id": "custom.cellOptions", "value": {"type": "color-text"}}]},
               {"matcher": {"id": "byName", "options": "OOM kill"}, "properties": [
                   {"id": "mappings", "value": [{"type": "value", "options": {
                       "1": {"text": "CÓ", "color": RED}, "0": {"text": "không", "color": GREEN}}}]},
                   {"id": "custom.cellOptions", "value": {"type": "color-text"}}]}]), 24, 12)
pages.append((pg, []))

# ---------------------------------------------------------------- write
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("*.json"):
    old.unlink()                      # pages that were renamed or removed
for page, variables in pages:
    path = OUT / f"{page.uid}.json"
    path.write_text(json.dumps(page.json(variables), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path.name} ({len(page.panels)} panels)")
