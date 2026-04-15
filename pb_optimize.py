# coding=gbk
from keras.models import load_model
from keras.layers import Input
from tensorflow.python.framework import graph_util, graph_io, dtypes
from tensorflow.core.framework import graph_pb2
import google.protobuf as pb
from tensorflow.python.platform import app
from tensorflow.python.platform import gfile
from tensorflow.python.tools import optimize_for_inference_lib
from keras import backend as K
import tensorflow as tf
import os.path as osp
import os

from yolo3.model import yolo_body

def remove_merge():
    old_gd = tf.get_default_graph().as_graph_def()
    old_nodes = old_gd.node
    
    names_to_remove = {} #產生一個dict記錄等等哪些節點要被砍掉
    for node in old_nodes: # for所有節點
        if node.op == 'Merge': # 當發現節點是Merge時
            # FusedBatchNorm_1=0, FusedBatchNorm=1
            # 將節點存到key，位置0存到value
            names_to_remove[node.name] = node.input[0]
            # 位置1因為要被砍，所以只存key
            names_to_remove[node.input[1]] = None
    print('remove merge: {names_to_remove}')

#def h5_to_pb(h5_model, output_dir, model_name, out_prefix="output_", log_tensorboard=True):
#    """.h5模型文件转换成pb模型文件
#    Argument:
#        h5_model: str
#            .h5模型文件
#        output_dir: str
#            pb模型文件保存路径
#        model_name: str
#            pb模型文件名称
#        out_prefix: str
#            根据训练，需要修改
#        log_tensorboard: bool
#            是否生成日志文件
#    Return:
#        pb模型文件
#    """
#    if os.path.exists(output_dir) == False:
#        os.mkdir(output_dir)
#    out_nodes = []
#    # 定义输出output1，output2，output3
#    for i in range(len(h5_model.outputs)):
#        out_nodes.append(out_prefix + str(i + 1))
#        tf.identity(h5_model.output[i], out_prefix + str(i + 1)) # tf.identity()函数用于返回一个和input一样的新的tensor

#    sess = K.get_session() # 获取keras已经建立的session

#    # 写入pb模型文件
#    init_graph = sess.graph.as_graph_def() # 得到当前的图的 GraphDef 部分，通过这个部分就可以完成从输入层到输出层的计算过程,不是新建一个tf.graphDef()，而是用当前图的。  
#    main_graph = graph_util.convert_variables_to_constants(sess, init_graph, out_nodes) # 模型freeze化，将变量值固定
#    main_graph_pured = tf.graph_util.remove_training_nodes(main_graph) # 移除训练用的节点
#    graph_io.write_graph(main_graph_pured, output_dir, name=model_name, as_text=False)
#    # 输出日志文件
#    if log_tensorboard:
#        from tensorflow.python.tools import import_pb_to_tensorboard
#        import_pb_to_tensorboard.import_to_tensorboard(os.path.join(output_dir, model_name), output_dir)



#def _main():

#    h5_file = 'model_data\yolo.h5'
#    output_dir = 'pb_file'
#    model_name = 'yolov3'

#    #h5_to_pb(h5_file, output_dir, model_name, out_prefix="output_")

#    frozen_graph = freeze_session(tf.keras.backend.get_session(), output_names=[out.op.name for out in model.outputs])
#    tf.train.write_graph(frozen_graph, './', 'xor.pbtxt', as_text=True)
#    tf.train.write_graph(frozen_graph, './', 'xor.pb', as_text=False)





if __name__ == '__main__':

    #  .h模型文件路径
    num_classes = 20
    input_path = ''
    weight_file = 'test.pb'
    MODEL_PB_PATH = os.path.join(input_path, weight_file)
    TF_EVENT_PATH = "./events/"

    graph_def = tf.GraphDef()
    #graph_def = tf.get_default_graph().as_graph_def()

    with gfile.FastGFile(MODEL_PB_PATH, 'rb') as f:
        #pb.text_format.Merge(f.read(), graph_def)
        graph_def.ParseFromString(f.read())
        tf.import_graph_def(graph_def, name='')
    #for node in graph_def.node:
    #    if node.op == "Switch":
    #        node.op = "Identity"
    #        del node.input[1]

    #tf.train.write_graph(graph_def, "./", "fixed_model.pb")

    tf.summary.FileWriter(TF_EVENT_PATH, graph=tf.get_default_graph())

    #h5_model = yolo_body(Input(shape=(None, None, 3)), 3, num_classes)
    #h5_model.load_weights(weight_file_path, by_name=True) #从路径中加载训练好的模型权重
    #h5_model.summary() #打印模型信息



    output_graph_name = weight_file[:-3] + '.pb'
    #  pb模型文件输出路径
    output_dir = osp.join(os.getcwd(),"pb_file")
    #h5_to_pb(h5_model, output_dir=output_dir, model_name=output_graph_name)
    #print('Finished')



    #_main()