# 台灣信用卡客戶帳單金額預測專案 (Credit Card Bill Prediction)

本專案採用 Kaggle 的「台灣信用卡客戶數據集（Taiwan Default Credit Card Clients）」，旨在透過機器學習與深度學習模型，依據客戶過去 5 個月的歷史帳單金額（`BILL_AMT2` 至 `BILL_AMT6`）來預測下一個月份的信用卡帳單繳交金額（`BILL_AMT1`）。

---

## 📊 模型表現與評估結果

本專案實作並比較了四種不同的迴歸模型，在 20% 的獨立測試集上評估指標如下：

| 模型名稱 | 平均絕對誤差 (MAE) | 均方根誤差 (RMSE) | 決定係數 ($R^2$) |
| :--- | :---: | :---: | :---: |
| **Linear Regression (線性迴歸)** | 8787.83 | 22858.09 | 0.9060 |
| **Random Forest (隨機森林)** | 9819.43 | 23754.19 | 0.8985 |
| **PyTorch MLP (多層感知器)** | 9839.57 | 23516.94 | 0.9005 |
| **PyTorch LSTM (長短期記憶網路)** | **8347.67** | **23007.62** | **0.9048** |

### 💡 關鍵發現：
1. **PyTorch LSTM 模型表現最佳**，取得了最低的平均絕對誤差 (MAE: **8347.67**)。這說明將帳單金額按時間順序 `[BILL_AMT6 -> BILL_AMT2]` 作為序列輸入，能有效捕捉客戶消費與帳單金額的週期性與時間規律。
2. **Linear Regression** 作為簡單的線性基線模型表現也非常強勁 ($R^2$: 0.9060)，顯示前幾個月份的帳單與下月帳單之間存在高度的線性相關。

---

## 📂 檔案結構

```bash
├── predict_bill.ipynb   # 完整的互動式 Jupyter Notebook（包含資料視覺化與分析）
├── predict_bill.py      # 可直接於終端機執行的 Python 腳本
├── .gitignore           # Git 忽略檔案設定
├── README.md            # 本專案說明文件
├── model_comparison.png # 各模型評估指標 (MAE, RMSE, R2) 的對比圖
├── loss_curves.png      # PyTorch 模型 (MLP & LSTM) 的訓練收斂曲線
└── predicted_vs_actual.png # 前 100 筆測試樣本的實際值與各模型預測值對比圖
```

---

## 🛠️ 環境需求與套件安裝

請確保您的電腦已安裝 Python 3.x 及其相關資料分析與深度學習套件：

```bash
pip install numpy pandas matplotlib seaborn scikit-learn torch kagglehub
```

---

## 🚀 運行方式

您可以直接執行 Python 腳本來自動下載數據集、進行預處理、訓練所有模型並輸出評估圖表：

```bash
python predict_bill.py
```

執行完成後，將會在同目錄下自動產生並更新三張圖表：
1. `model_comparison.png`
2. `loss_curves.png`
3. `predicted_vs_actual.png`

或者，您也可以使用 Jupyter Notebook 或 Google Colab 開啟並逐格執行 `predict_bill.ipynb` 以取得更詳細的資料視覺化與訓練歷程。