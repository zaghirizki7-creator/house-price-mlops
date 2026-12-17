import json

panels = [
    ("Request per detik", "sum(rate(api_requests_total[1m]))"),
    ("Latency p95 (detik)", "histogram_quantile(0.95, sum by (le) (rate(api_request_latency_seconds_bucket[5m])))"),
    ("Error rate", 'sum(rate(api_requests_total{status=~"4..|5.."}[1m])) / sum(rate(api_requests_total[1m]))'),
    ("Versi model", "model_version"),
    ("Rata-rata harga prediksi", "rate(predicted_price_usd_sum[1m]) / rate(predicted_price_usd_count[1m])"),
    ("Rata-rata GrLivArea", "rate(input_grlivarea_sum[1m]) / rate(input_grlivarea_count[1m])"),
    ("Memori API (byte)", "process_resident_memory_bytes"),
]

dashboard = {
    "uid": "house-price",
    "title": "House Price Monitoring",
    "refresh": "5s",
    "time": {"from": "now-15m", "to": "now"},
    "panels": [
        {
            "id": i + 1,
            "title": title,
            "type": "timeseries",
            "datasource": {"type": "prometheus", "uid": "prometheus"},
            "gridPos": {"x": (i % 2) * 12, "y": (i // 2) * 8, "w": 12, "h": 8},
            "targets": [{"refId": "A", "expr": expr}],
        }
        for i, (title, expr) in enumerate(panels)
    ],
}

with open("monitoring/grafana/dashboards/house-price.json", "w") as f:
    json.dump(dashboard, f, indent=2)