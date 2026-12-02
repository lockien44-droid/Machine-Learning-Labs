# Lab04 — Dự đoán giá trị nhà với Boston Housing

MLP dùng PyTorch, ba mô hình đối chiếu là Linear Regression, Decision Tree và Random Forest. Dữ liệu có 506 dòng, 13 đặc trưng và mục tiêu medv theo đơn vị 1.000 USD. RMSE và MAE nhân 1.000 để đổi sang USD.

## Dữ liệu và thực nghiệm

Các cột đầu vào theo thứ tự là crim, zn, indus, chas, nox, rm, age, dis, rad, tax, ptratio, b, lstat. CSV nằm trong Data/raw/BostonHousing.csv. Chia train/test với seed 42, tách validation từ train với seed 43. Chỉ fit imputer và scaler trên train. Chọn cấu hình và epoch bằng validation, giữ nguyên mô hình đã chọn để đánh giá test.

- train: 323 dòng.
- validation: 81 dòng.
- test: 102 dòng.
## Kết quả

Lượt chạy `20261202_004844_mlp_comparison`.

| Mô hình | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| mlp | 13.3342 | 3.6516 | 2.4738 | 0.8182 |
| linear_regression | 25.2444 | 5.0244 | 3.2321 | 0.6558 |
| decision_tree | 21.7250 | 4.6610 | 3.0558 | 0.7038 |
| random_forest | 10.5821 | 3.2530 | 2.1800 | 0.8557 |
| mean_baseline | 74.3706 | 8.6238 | 6.1724 | -0.0141 |

Random Forest đạt RMSE thấp nhất trên test. Một seed và bộ dữ liệu nhỏ chưa đủ khẳng định thứ hạng ổn định trên dữ liệu mới.

## Chạy lại

Từ thư mục gốc repository, cài thư viện bằng `python -m pip install -r Lab04/requirements.txt`.

```powershell
python -m Lab04.src.pipeline
python -m Lab04.src.predict --run-id 20261202_004844_mlp_comparison --input Lab04/Data/demo/example_features.csv --output Lab04/predictions_boston.csv
```

Có thể dùng --quick để kiểm tra pipeline với năm epoch. Kết quả dự đoán gồm prediction_1000_usd, prediction_usd và run_id. Tệp đầu ra phải là tệp mới.

## Kiến trúc và lưu mô hình

model.py khai báo mạng MLP, train.py quản lý Adam, MSE và early stopping. hidden xác định số neuron của từng lớp. Có thể cấu hình hidden_activations, dropout_rate, output_activation và weight_decay. Định dạng checkpoint có phiên bản, lưu kiến trúc và trọng số. scaler.joblib chứa imputer và scaler học từ train. schema.json ghi cột và đơn vị của Boston.

## Giới hạn

Dữ liệu lịch sử theo khu vực, có giá trị mục tiêu bị giới hạn trên. Cột b được xây dựng từ thành phần dân cư, cần thận trọng khi diễn giải tác động. Chưa kiểm chứng định giá nhà hiện tại hoặc chuyển sang thị trường khác. Cần đánh giá nhiều seed, theo vùng và phân tích lỗi.


[Báo cáo chi tiết](docs/Lab04_Report.md) | [Kết quả lượt chạy](results/20261202_004844_mlp_comparison/report.md)

## Dữ liệu tiền xử lý

Sau mỗi lượt chạy thành công, pipeline cập nhật Data/preprocessing/ gồm CSV các tập chia, CSV đặc trưng chuẩn hóa, scaled.npz và metadata.json. Bản riêng của từng lượt vẫn nằm trong results/<run_id>/preprocessing/.

## Notebook thực hành

Mở [Lab04_BostonHousing.ipynb](notebook/Lab04_BostonHousing.ipynb) trong VS Code hoặc Jupyter, chọn kernel Python đã cài thư viện Lab04 và IPython/ipykernel. Chạy các ô theo thứ tự. Notebook mặc định đọc kết quả Boston đã lưu; mục 8 cho phép bật chạy lại pipeline.

## Mô hình đã huấn luyện

Sau lượt chạy thành công, pipeline lưu bản sao tại models/<run_id>/ gồm mlp.pt, ba mô hình đối chiếu .joblib, scaler.joblib và schema.json. models/latest.json chỉ đến bộ mới nhất. Các lượt cũ giữ thư mục riêng để tránh trộn mô hình và scaler giữa các lần chạy. Thư mục models được Git bỏ qua vì chứa đầu ra sinh từ huấn luyện. Lệnh predict hiện vẫn nhận --run-id và đọc bộ gốc trong results.
