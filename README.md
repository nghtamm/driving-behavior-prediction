# 🚗 Ứng dụng học sâu trong phát hiện hành vi của người điều khiển xe ô tô
Bài tập lớn: Trí tuệ nhân tạo (Học kì 2 - Năm 3 - Học viện Ngân hàng)

## Mục lục
* [Thông tin cơ bản](#thông-tin-cơ-bản)
* [Techstack](#techstack)
* [Thư viện sử dụng](#thư-viện-sử-dụng)
* [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)

## Thông tin cơ bản
Xây dựng ba mô hình học sâu theo kiến trúc mạng neuron tích chập CNN nhằm phát hiện hành vi của người điều khiển xe ô tô:
- AlexNet
- VGG16
- GoogLeNet (Inception V1)

Các mô hình phân loại hành vi thành 5 nhóm: lái xe an toàn, nghe điện thoại, nhắn tin, rẽ hướng và hành vi khác. Giao diện người dùng cho phép upload ảnh hoặc video (JPG, JPEG, PNG, MP4) và chọn mô hình để dự đoán.

**Bộ dữ liệu**
- [Driver Behavior Dataset (Kaggle)](https://www.kaggle.com/datasets/robinreni/revitsone-5class), lưu tại `dataset/Revitsone-5classes`

**Nhóm tác giả**
- [Nguyễn Hoàng Tâm](https://github.com/nghtamm)
- [Phạm Ngọc Nghiệp](https://github.com/xxelxt)
- [Nguyễn Huy Phước](https://github.com/DurkYerunz)

## Techstack
- Ngôn ngữ lập trình Python 3.11, Jupyter Notebook
- TensorFlow (Keras)
- Streamlit

## Thư viện sử dụng
```
pandas
numpy
matplotlib
seaborn
scikit-learn
scikit-image
opencv-python
pillow
tensorflow
streamlit
```

## Hướng dẫn sử dụng
Yêu cầu: Python 3.11, [Git LFS](https://git-lfs.com/) để tải các file mô hình `.h5`

Chạy giao diện người dùng:
```bash
git lfs pull
pip install -r requirements.txt
streamlit run app.py
```

Huấn luyện lại mô hình bằng notebook `driver-behavior.ipynb` thông qua Jupyter Notebook, JupyterLab hoặc Visual Studio Code với extension Jupyter
