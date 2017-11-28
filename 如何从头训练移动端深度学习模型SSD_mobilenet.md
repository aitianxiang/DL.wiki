Welcome to the DL wiki!
  本文教你在GPU上训练自己的ssd_mobilenet模型，CPU就算了，训练个7天7夜不是梦，如果你非要走CPU，给我发邮件（tianxiangai@pku.edu.cn）我教你呀～
  首先，你得装好你的python，tensorflow以及各种依赖，这里我用的python2.7 tensorflow1.2.1，cuda5.1，依赖就不一一列举了后面遇到坑再说。
  model下载：https://codeload.github.com/tensorflow/models/zip/master
  数据集下载：http://cvlab.postech.ac.kr/~mooyeol/pascal_voc_2012/VOCtrainval_11-May-2012.tar（tensorflow官方给出的demo是根据coco数据集训练的pb模型，为了证明从头训练的清白，这里用pascal VOC数据集）
下面就要开始排坑啦～～

1，准备record文件
* * * $ cd models-master/research/
* * * $ mkdir object_detection/ssd_model
* * * 把前面下载好的数据集解压到ssd_model文件夹内，然后执行第一个文件：
* * * $ python create_pascal_tf_record.py --label_map_path=object_detection/data/pascal_label_map.pbtxt --data_dir=object_detection/ssd_model/VOCdevkit --year=VOC2012 --set=train -－output_path=object_detection/ssd_model/pascal_train.record

* * * ### 注意，坑来啦：
* * * 1.1，运行时总是报找不到object_detection.xx路径等一系列问题，不需要修改文件里面内容，如果修改文件，你可能要改一个世纪，你只需要执行下面几条命令即可：
* * * $ cp object_detection/dataset_tools/create_pascal_tf_record.py ./
* * * 1.2，你可能会遇到下面的错误：
* * * Traceback (most recent call last):
* * *   File "object_detection/dataset_tools/create_pascal_tf_record.py", line 38, in <module>
* * *     from object_detection.utils import label_map_util
* * *   File "/home/wangshanshan/models-master/research/object_detection/utils/label_map_util.py", line 22, in <module>
* * *     from object_detection.protos import string_int_label_map_pb2
* * * ImportError: cannot import name string_int_label_map_pb2
* * * 你可以试试这串代码：
* * * $ protoc object_detection/protos/*.proto --python_out=.
* * * 如果这串代码报错，说明你的protoc版本不对，或者没有安装protoc，你需要安装protoc3.3，下面是安装代码：
* * *   150  mkdir protoc_3.3
* * *   151  cd protoc_3.3/
* * *   152  wget https://github.com/google/protobuf/releases/download/v3.3.0/protoc-3.3.0-linux-x86_64.zip
* * *   153  ls
* * *   154  chmod 775 protoc-3.3.0-linux-x86_64.zip
* * *   155  unzip protoc-3.3.0-linux-x86_64.zip
* * *   156  cd ..
* * *   157  pwd
* * *   158  /home/aitianxiang/deeplearning/ssd_test/models-master/research/protoc_3.3/bin/protoc object_detection/protos/*.proto --python_out=./
* * * 解决完这两个问题就应该可以创建record了
* * * 再执行：
* * * python create_pascal_tf_record.py --label_map_path=object_detection/data/pascal_label_map.pbtxt --data_dir=object_detection/ssd_model/VOCdevkit --year=VOC2012 --set=val --output_path=object_detection/ssd_model/pascal_val.record

这样在ssd_model下面生成了pascal_train.record和pascal_val.record两个文件
复制object_detection/data/pascal_label_map.pbtxt到ssd_model文件夹
复制object_detection/samples/configs/ssd_mobilenet_v1_pets.config到ssd_model文件夹

2，准备mobilenet和训练的config pipeline
   修改object_detection/samples/configs/ssd_mobilenet_v1_pets.config文件，修改内容如下：
   num_classes : 20 （因为pascal VOC数据集是20类）
   num_steps: 30000 （如果是GPU的话，30000步轻轻松松，我这里用的两根1080ti 速度大概是0.45 sec/step，如果是CPU的话建议30步）
   train_input_reader: {
   tf_record_input_reader {
    input_path: "/home/xxx/models-master/research/object_detection/ssd_model/pascal_train.record"//改成你自己的上面生成的record文件路径，下同
   }
    label_map_path: "/home/xxx/models-master/research/object_detection/ssd_model/pascal_label_map.pbtxt"
   }
   eval_input_reader: {
     tf_record_input_reader {
     input_path: "/home/xxx/models-master/research/object_detection/ssd_model/pascal_val.record"
   }
   label_map_path: "/home/xxx/models-master/research/object_detection/ssd_model/pascal_label_map.pbtxt"
    shuffle: false
    num_readers: 1
   }
   下载ssd_model:http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v1_coco_11_06_2017.tar.gz
   下载完成后，解压到object_detection/ssd_model文件夹
   解压完成后继续修改object_detection/samples/configs/ssd_mobilenet_v1_pets.config文件，修改内容如下：
   fine_tune_checkpoint: "/home/xxx/models-master/ssd_model/ssd_mobilenet/model.ckpt"//你自己的解压路径

3，开始训练
   执行命令：
   $ cp object_detection/train.py ./
   $ python train.py --train_dir object_detection/train --pipeline_config_path object_detection/ssd_model/ssd_mobilenet_v1_pets.config
* * * 坑又来啦～～～
* * * 3.1 如果报找不到nets，不需要修改文件里面内容！！！如果修改文件，你可能要改一个世纪，你同样只需要执行下面几条命令即可：
* * *    $ cp -rf slim/nets/ ./
* * *    $ cp -rf slim/nets/ to anywhere u want!

* * * 3.2 找不到 deployment
* * * Traceback (most recent call last):
* * *   File "train.py", line 49, in <module>
* * *     from object_detection import trainer
* * *   File "/home/wangshanshan/models-master/research/object_detection/trainer.py", line 33, in <module>
* * *     from deployment import model_deploy
* * * ImportError: No module named deployment
* * * 执行命令：
* * *    $ cp -rf slim/deployment/ object_detection/

* * * 3.3 cudnn版本是5.0得升级成5.1，报错如下：
* * * 2017-11-28 16:50:31.742369: E tensorflow/stream_executor/cuda/cuda_dnn.cc:352] Loaded runtime CuDNN library: 5005 (compatibility version 5000) but source was compiled with 5110 (compatibility version 5100).  If using a binary install, upgrade your CuDNN library to match.  If building from sources, make sure the library loaded at runtime matches a compatible version specified during compile configuration.
* * * 2017-11-28 16:50:31.743057: F tensorflow/core/kernels/conv_ops.cc:671] Check failed: stream->parent()->GetConvolveAlgorithms(&algorithms)
* * * 解决办法：
* * * 下载cudnnv5.1
* * * 重新编译cudnnv5.1（如果自己整不了，可以给我发邮件tianxiangai@pku.edu.cn，我把我的cudnn发给你）
* * * 设置环境变量:
* * *    $ vim ~/.bashrc
* * * 在最下面输入:
* * *    $ export LD_LIBRARY_PATH=/home/aitianxiang/deeplearning/cudnnv5.1/lib64:$LD_LIBRARY_PATH
* * *    $ source ~/.bashrc
* * * 再执行：
* * *    $ python train.py --train_dir object_detection/train --pipeline_config_path object_detection/ssd_model/ssd_mobilenet_v1_pets.config
* * * 执行成功，就等训练完成吧
* * * 完成后，再次执行上面命令，可以看到object_detection/train下生成了模型

4，将生成的模型专程移动端所需的.pb文件
执行：
   $ cp object_detection/export_inference_graph.py ./
   $ python export_inference_graph.py --input_type image_tensor --pipeline_config_path object_detection/ssd_model/ssd_mobilenet_v1_pets.config --trained_checkpoint_prefix object_detection/train/model.ckpt-30000 --output_directory object_detection/ssd_model/model/
  上面的model.ckpt-30000后面的数字是你训练的步数

* * * 4.1 如果出现参数之类的问题我忘记截图了，也可以发邮件找我～
* * *     只记得改了object_detection/exporter.py的401行：optimize_graph=True 改成了optimize_graph=False
* * * 完成后，再次执行上面命令，可以看到object_detection/ssd_model/model/下生成了pb模型
新建labels.txt文件，文件内容如下：
aaaaaaaa
aeroplane
bicycle
bird
boat
bottle
bus
car
cat
chair
cow
diningtable
dog
horse
motorbike
person
pottedplant
sheep
sofa
train
tvmonitor
第一行随便加几个字符，第二行开始添加name，因为取分类name时是从1开始，而不是0
，也可以在java取分类时-1
最后，把生成的frozen_inference_graph.pb文件和自己创建的.txt文件复制到tensorflow adroid项目中：
* * * 修改DetectorActivity的TF_OD_API_MODEL_FILE和TF_OD_API_LABELS_FILE为自己训练好的模型

最后的最后，如果你在运行tensorflow android demo的时候有 bug也可以邮件我，我也可以教你～
祝大家好运～




  


    











