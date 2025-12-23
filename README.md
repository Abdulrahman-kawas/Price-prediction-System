# 中古品価格予測システム / Used Item Price Prediction System

## 概要 / Overview
過去の査定データ（媒体・ランク・価格）を用いて、
次回 auction2 における落札価格を予測するシステムです。

This system predicts the next auction2 winning price using historical
pricing data (market, rank, and price).

ランクには明確な順序関係があるため、
単調性を保証できる Isotonic Regression を用いて推論を行っています。

Because item ranks have a strict order, Isotonic Regression is used
to ensure monotonic price behavior.

---

## ディレクトリ構成 / Directory Structure

pip install -r requirements.txt
