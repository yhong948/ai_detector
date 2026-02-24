# New AI Detector

Project description goes here.

我的主要任务:
  1.通过脚本先处理数据集使其满足我们的标签
  2.写一个脚本将所有数据分类成跑的结果和原本标注一样和不一样的两类



步骤一:
   使用src文件中的脚本处理我的数据集
   
   运行脚本所需要使用的命令行：
   # 1. 确保在 WSL 里安装了依赖 (如果没有的话)
pip install opencv-python openvino numpy

   # 2. 运行脚本 (注意用了 python3 和 反斜杠 \)
python3 src/ai_detector_model.py \
  --model "models/RobotDetectionModel/Model/0526.onnx" \
  --images "docs/XJTLU RoboMaster/train/images" \
  --output "docs/output_dataset/labels_auto_generated"


