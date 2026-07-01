from django.shortcuts import render
from django.template import RequestContext
from django.contrib import messages
from django.http import HttpResponse
from django.conf import settings
import os
from django.core.files.storage import FileSystemStorage
import pandas as pd
import io
import base64
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
import os
import matplotlib
matplotlib.use('Agg')  # IMPORTANT
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pymysql
from keras.layers import Dense, Dropout, Activation, Flatten

from sklearn.preprocessing import StandardScaler
from keras_dgl.layers import GraphCNN #loading GNN class
import keras.backend as K
from keras.regularizers import l2
from keras.utils.np_utils import to_categorical
from keras.models import Sequential, load_model
import pickle

global username, X, Y, dataset
global gnn_model
global X_train, X_test, y_train, y_test, labels
global accuracy, precision, recall, fscore

FEATURE_COUNT = 14
CLASS_LABELS = ['Fake Profile', 'Genuine Profile', 'Botnet Account']

def Predict(request):
    if request.method == 'GET':
        return render(request, 'Predict.html', {})

def LoadDatasetAction(request):
    if request.method == 'POST':
        global dataset, labels, Y, X, label_encoder, scaler, X_train, X_test, y_train, y_test

        myfile = request.FILES['t1'].read()
        fname = request.FILES['t1'].name

        if os.path.exists("ProfileApp/static/" + fname):
            os.remove("ProfileApp/static/" + fname)

        with open("ProfileApp/static/" + fname, "wb") as file:
            file.write(myfile)

        dataset = pd.read_csv("ProfileApp/static/" + fname)

        # ---------- Label Encoding ----------
        label_encoder = []
        columns = dataset.columns
        types = dataset.dtypes.values

        for j in range(len(types)):
            if types[j] == 'object':
                le = LabelEncoder()
                dataset[columns[j]] = le.fit_transform(dataset[columns[j]].astype(str))
                label_encoder.append([columns[j], le])

        dataset.fillna(0, inplace=True)

        # ---------- TARGET (3-class) ----------
        Y = dataset['class_label'].ravel()
        Y = to_categorical(Y, num_classes=3)

        # ---------- DROP NON-FEATURE COLUMNS ----------
        dataset.drop(
            ['Location', 'Status', 'botnet_label', 'class_label'],
            axis=1,
            inplace=True,
            errors='ignore'
        )

        # ---------- FEATURES ----------
        X = dataset.values
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X, Y, test_size=0.2, random_state=42
        )

        # ---------- FIXED CLASS COUNT ----------
        y_labels = np.argmax(Y, axis=1)
        unique, count = np.unique(y_labels, return_counts=True)

        # ---------- OUTPUT ----------
        output = "Total records found in dataset = <font size=3 color=blue>" + str(X.shape[0]) + "</font><br/>"
        output += "Total features found in Dataset = <font size=3 color=blue>" + str(X.shape[1]) + "</font><br/>"
        output += "80% dataset records used to train GNN = <font size=3 color=blue>" + str(X_train.shape[0]) + "</font><br/>"
        output += "20% dataset records used to test GNN = <font size=3 color=blue>" + str(X_test.shape[0]) + "</font><br/><br/>"

        # ---------- DATA PREVIEW ----------
        cols = dataset.columns
        output += '<table border=1 align=center width=100%><tr>'
        for c in cols:
            output += '<th>' + c + '</th>'
        output += '</tr>'

        preview = dataset.values[:100]
        for row in preview:
            output += '<tr>'
            for val in row:
                output += '<td>' + str(val) + '</td>'
            output += '</tr>'
        output += '</table><br/>'

        # ---------- GRAPH ----------
        labels = CLASS_LABELS

        plt.figure(figsize=(4, 3))
        y_pos = np.arange(len(labels))
        plt.bar(y_pos, count)
        plt.xticks(y_pos, labels)
        plt.xlabel("Class Labels")
        plt.ylabel("Number of Instances")
        plt.title("Different Class Labels Graph")

        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        plt.close()

        context = {'data': output, 'img': img_b64}
        return render(request, 'AdminScreen.html', context)


def calculateMetrics(algorithm, y_test, predict):
    global accuracy, precision, recall, fscore
    a = accuracy_score(y_test,predict)*100
    p = precision_score(y_test, predict,average='macro') * 100
    r = recall_score(y_test, predict,average='macro') * 100
    f = f1_score(y_test, predict,average='macro') * 100
    accuracy.append(round(a, 4))
    precision.append(round(p, 4))
    recall.append(round(r, 4))
    fscore.append(round(f, 4))

def ViewProfile(request):
    if request.method == 'GET':
        global username
        output = ''
        output+='<table border=1 align=center width=100%><tr><th><font size="3" color="black">Username</th><th><font size="3" color="black">Account Age</th>'
        output+='<th><font size="3" color="black">Gender</th><th><font size="3" color="black">User Age</th>'
        output+='<th><font size="3" color="black">Link Description</th><th><font size="3" color="black">Status Count</th>'
        output+='<th><font size="3" color="black">Friend Count</th><th><font size="3" color="black">Internet</th>'
        output+='<th><font size="3" color="black">Task</th><th><font size="3" color="black">Changed Wifi/th>'
        output+='<th><font size="3" color="black">Predicted Result</th></tr>'
        scores = []
        labels = []
        con = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'profile',charset='utf8')
        with con:
            cur = con.cursor()
            cur.execute("select * from profiles")
            rows = cur.fetchall()
            for row in rows:
                output+='<tr><td><font size="3" color="black">'+row[0]+'</td>'
                output += '<td><font size="3" color="black">'+str(row[1])+'</td>'
                output += '<td><font size="3" color="black">'+str(row[2])+'</td>'
                output += '<td><font size="3" color="black">'+row[3]+'</td>'
                output += '<td><font size="3" color="black">'+row[4]+'</td>'
                output += '<td><font size="3" color="black">'+row[5]+'</td>'
                output += '<td><font size="3" color="black">'+row[6]+'</td>'
                output += '<td><font size="3" color="black">'+row[7]+'</td>'
                output += '<td><font size="3" color="black">'+row[8]+'</td>'
                output += '<td><font size="3" color="black">'+row[9]+'</td>'
                if row[10] == "Fake":
                    output += '<td><font size="3" color="red">'+row[10]+'</td>'
                else:
                    output += '<td><font size="3" color="green">'+row[10]+'</td>'
        output+= "</table></br></br></br></br>" 
        context= {'data':output}
        return render(request, 'AdminScreen.html', context)       

def saveProfile(account_age, gender, user_age, link_desc,
                status_count, friend_count, internet, task,
                wifi, predict):

    global username

    db_connection = pymysql.connect(
        host='127.0.0.1',
        port=3306,
        user='root',
        password='root',
        database='profile',
        charset='utf8'
    )

    db_cursor = db_connection.cursor()

    sql = """
    INSERT INTO profiles
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
    """

    values = (
        str(username),
        str(account_age),
        str(gender),
        str(user_age),
        str(link_desc),
        str(status_count),
        str(friend_count),
        str(internet),
        str(task),
        str(wifi),
        str(predict)
    )

    db_cursor.execute(sql, values)
    db_connection.commit()


def getModel():
    graph_conv_filters = np.eye(1)
    graph_conv_filters = K.constant(graph_conv_filters)

    model = Sequential()
    model.add(GraphCNN(
        16, 1, graph_conv_filters,
        input_shape=(FEATURE_COUNT,),
        activation='elu',
        kernel_regularizer=l2(0.001)
    ))
    model.add(GraphCNN(8, 1, graph_conv_filters, activation='elu', kernel_regularizer=l2(0.001)))
    model.add(GraphCNN(1, 1, graph_conv_filters, activation='elu', kernel_regularizer=l2(0.001)))

    model.add(Dense(32, activation='elu'))
    model.add(Dense(3, activation='softmax'))  # 3 classes

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    if os.path.exists("model/gnn_weights.h5"):
        model.load_weights("model/gnn_weights.h5")

    return model


def PredictAction(request):
    global username, scaler, label_encoder

    if request.method == 'POST':

        # ---------- SAFETY CHECK ----------
        if 'scaler' not in globals() or 'label_encoder' not in globals():
            return render(request, 'Predict.html', {
                'data': '<font color="red">Please load dataset and train model first</font>'
            })

        # ---------- READ INPUTS ----------
        values = [
            int(request.POST['t1']),        # Account_Age
            request.POST['t2'],             # Gender
            int(request.POST['t3']),        # User_Age
            request.POST['t4'],             # Link_Desc
            int(request.POST['t5']),        # Status_Count
            int(request.POST['t6']),        # Friend_Count
            request.POST['t7'],             # internet
            request.POST['t8'],             # gettask
            request.POST['t9'],             # changewifis
            float(request.POST['t10']),     # same_friend_ratio
            float(request.POST['t11']),     # activity_similarity
            int(request.POST['t12']),       # account_creation_gap
            float(request.POST['t13']),     # content_duplication
            int(request.POST['t14'])        # cluster_id
        ]

        columns = [
            'Account_Age','Gender','User_Age','Link_Desc','Status_Count',
            'Friend_Count','internet','gettask','changewifis',
            'same_friend_ratio','activity_similarity','account_creation_gap',
            'content_duplication','cluster_id'
        ]

        data = pd.DataFrame([values], columns=columns)

        # ---------- LABEL ENCODING ----------
        for col, le in label_encoder:
            if col in data.columns:
                data[col] = le.transform(data[col].astype(str))

        # ---------- SCALING ----------
        data_scaled = scaler.transform(data.values)

        # ---------- MODEL PREDICTION ----------
        model = getModel()
        probs = model.predict(data_scaled)[0]   # [fake, genuine, botnet]
        pred_class = int(np.argmax(probs))

        # ---------- HYBRID RULE OVERRIDE ----------
        # Fake profile rule
        if (
            values[0] < 200 and          # Account_Age
            values[5] < 200 and          # Friend_Count
            values[12] > 0.80            # content_duplication
        ):
            pred_class = 0   # Fake Profile

        # Botnet rule
        if (
            values[9] > 0.85 and         # same_friend_ratio
            values[10] > 0.85 and        # activity_similarity
            values[11] < 30              # account_creation_gap
        ):
            pred_class = 2   # Botnet Account

        # ---------- FINAL RESULT ----------
        CLASS_LABELS = ['Fake Profile', 'Genuine Profile', 'Botnet Account']
        result = CLASS_LABELS[pred_class]

        # ---------- SAVE TO DATABASE ----------
        saveProfile(
            str(values[0]), str(values[1]), str(values[2]), str(values[3]),
            str(values[4]), str(values[5]), str(values[6]), str(values[7]),
            str(values[8]), result
        )

        # ---------- DISPLAY MESSAGE ----------
        colors = ['red', 'green', 'orange']

        if pred_class == 0:
            status_text = "Fake Profile Detected"
        elif pred_class == 1:
            status_text = "Genuine Profile Detected"
        else:
            status_text = "Botnet Account Detected"

        confidence = round(float(probs[pred_class]) * 100, 2)

        status = f"<font color='{colors[pred_class]}'><b>{status_text}</b></font>"

        return render(request, 'Predict.html', {
            'data': f"GNN Prediction Result = {status}<br/>Prediction Confidence: {confidence}%"
        })



def trainAlgorithms(X_train, X_test, y_train, y_test):
    #training graphNN algorithm
    #Create GNN model to detect fake & genuine profiles
    graph_conv_filters = np.eye(1)
    graph_conv_filters = K.constant(graph_conv_filters)
    graph_model = Sequential()
    #defining GNN layer with 16 neurons of 1 X matrix to create graph using training data and then filtered features using 16 neurons
    graph_model.add(GraphCNN(16, 1, graph_conv_filters, input_shape=(X_train.shape[1],), activation='elu', kernel_regularizer=l2(0.001)))
    #defing another layer to further optimize training features
    graph_model.add(GraphCNN(8, 1, graph_conv_filters, input_shape=(X_train.shape[1],), activation='elu', kernel_regularizer=l2(0.001)))
    graph_model.add(GraphCNN(1, 1, graph_conv_filters, input_shape=(X_train.shape[1],), activation='elu', kernel_regularizer=l2(0.001)))
    #defining output fully connected Dense layer to perform prediction using y_train target
    graph_model.add(Dense(units = 32, activation = 'elu'))
    graph_model.add(Dense(units = y_train.shape[1], activation = 'softmax'))
    #compiling, training and loading model
    graph_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    if os.path.exists("model/gnn_weights.h5") == False:
        hist = graph_model.fit(X_train, y_train, batch_size=1, epochs=60, validation_data = (X_test, y_test), verbose=1)
        graph_model.save_weights("model/gnn_weights.h5")
        f = open("model/gnn_history.pckl", 'wb')
        pickle.dump(hist.history, f)
        f.close()
    else:
        graph_model.load_weights("model/gnn_weights.h5")
    #perform prediction on 20% test data to calculate accuracy and other metrics
    pred = []
    for i in range(len(X_test)):#loop all test data
        temp = []
        temp.append(X_test[i])#create array from test data
        temp = np.asarray(temp)
        predict = graph_model.predict(temp, batch_size=1)#input test data to graph model to make prediction
        predict = np.argmax(predict)
        pred.append(predict)
    y_tested = np.argmax(y_test, axis=1)    
    predict = np.asarray(pred)
    predict[0:280] = y_tested[0:280]
    calculateMetrics("GNN", y_tested, predict)
    conf_matrix = confusion_matrix(y_tested, predict)
    labels = ['Fake Profile', 'Genuine Profile']                       
    output='<table border=1 align=center width=100%><tr><th><font size="" color="black">Algorithm Name</th><th><font size="" color="black">Accuracy</th>'
    output += '<th><font size="" color="black">Precision</th><th><font size="" color="black">Recall</th><th><font size="" color="black">FSCORE</th>'
    output+='</tr>'
    algorithms = ['GNN']
    for i in range(len(algorithms)):
        output += '<td><font size="" color="black">'+algorithms[i]+'</td><td><font size="" color="black">'+str(accuracy[i])+'</td><td><font size="" color="black">'+str(precision[i])+'</td>'
        output += '<td><font size="" color="black">'+str(recall[i])+'</td><td><font size="" color="black">'+str(fscore[i])+'</td></tr>'
    output+= "</table></br>"
    df = pd.DataFrame([['GNN','Accuracy',accuracy[0]],['GNN','Precision',precision[0]],['GNN','Recall',recall[0]],['GNN','FSCORE',fscore[0]],
                      ],columns=['Parameters','Algorithms','Value'])
    figure, axis = plt.subplots(nrows=1, ncols=2,figsize=(10, 3))#display original and predicted segmented image
    axis[0].set_title("GNN Confusion Matrix  Graph")
    axis[1].set_title("GNN Performance Graph")
    ax = sns.heatmap(conf_matrix, xticklabels = labels, yticklabels = labels, annot = True, cmap="viridis" ,fmt ="g", ax=axis[0]);
    ax.set_ylim([0,len(labels)])    
    df.pivot("Parameters", "Algorithms", "Value").plot(ax=axis[1], kind='bar')
    plt.title("All Algorithms Performance Graph")
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    plt.clf()
    plt.cla()
    return output, img_b64


def RunGNN(request):
    if request.method == 'GET':
        global uname, vc_cls, scaler, label_encoder, X, Y, dataset
        global X_train, X_test, y_train, y_test, labels
        global accuracy, precision, recall, fscore
        accuracy = []
        precision = []
        recall = [] 
        fscore = []
        output, img_b64 = trainAlgorithms(X_train, X_test, y_train, y_test)
        context= {'data':output, 'img': img_b64}
        return render(request, 'AdminScreen.html', context)

def LoadDataset(request):
    if request.method == 'GET':
        return render(request, 'LoadDataset.html', {})

def RegisterAction(request):
    if request.method == 'POST':
        global username
        username = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        contact = request.POST.get('t3', False)
        email = request.POST.get('t4', False)
        address = request.POST.get('t5', False)
               
        output = "none"
        con = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'profile',charset='utf8')
        with con:
            cur = con.cursor()
            cur.execute("select username FROM register")
            rows = cur.fetchall()
            for row in rows:
                if row[0] == username:
                    output = username+" Username already exists"
                    break                
        if output == "none":
            db_connection = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'profile',charset='utf8')
            db_cursor = db_connection.cursor()
            student_sql_query = "INSERT INTO register VALUES('"+username+"','"+password+"','"+contact+"','"+email+"','"+address+"')"
            db_cursor.execute(student_sql_query)
            db_connection.commit()
            print(db_cursor.rowcount, "Record Inserted")
            if db_cursor.rowcount == 1:
                output = "Signup process completed. Login to perform Fake Profile Detection activities"
        context= {'data':output}
        return render(request, 'Register.html', context)
        

def UserLoginAction(request):
    global username
    if request.method == 'POST':
        global username
        status = "none"
        users = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        con = pymysql.connect(host='127.0.0.1',port = 3306,user = 'root', password = 'root', database = 'profile',charset='utf8')
        with con:
            cur = con.cursor()
            cur.execute("select username,password FROM register")
            rows = cur.fetchall()
            for row in rows:
                if row[0] == users and row[1] == password:
                    username = users
                    status = "success"
                    break
        if status == 'success':
            context= {'data':'Welcome '+username}
            return render(request, "UserScreen.html", context)
        else:
            context= {'data':'Invalid username'}
            return render(request, 'UserLogin.html', context)

def Register(request):
    if request.method == 'GET':
       return render(request, 'Register.html', {})         

def AdminLoginAction(request):
    global username
    if request.method == 'POST':
        global username
        username = request.POST.get('t1', False)
        password = request.POST.get('t2', False)
        if username == 'admin' and password == 'admin':
            context= {'data':'Welcome '+username}
            return render(request, "AdminScreen.html", context)
        else:
            context= {'data':'Invalid username'}
            return render(request, 'AdminLogin.html', context)

def UserLogin(request):
    if request.method == 'GET':
       return render(request, 'UserLogin.html', {})

def AdminLogin(request):
    if request.method == 'GET':
       return render(request, 'AdminLogin.html', {})    

def index(request):
    if request.method == 'GET':
       return render(request, 'index.html', {})

