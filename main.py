import numpy as np
import pandas as pd
import sys

#global vairables
lembda = 0 #regualarization isn't helpful here, since only 8 features 
alpha = 0.001
iteration = 8001
weights = np.array([10.66366203,  1.64379697, -2.06590575,  7.36829427, -2.69163017, -5.0653368, 7.80302865,  6.52743948]) #copied after training
bias = 75.74474402678904 #copied after training
trainFromData = False

#weights and biases
#W: [10.66366203  1.64379697 -2.06590575  7.36829427 -2.69163017 -5.0653368
#  7.80302865  6.52743948] B: 75.74474402678904

def clean_data():
    """
    data: Study_hours/day,Sleep_hours/day,Screen_time/day,Questions_solved/day,Avg_freqOfA_badHabit/week,Junk_food/week,Classes_attended_last_7,Mock_avg,Score(out_of_100),Pass 
    remove examples with unrealistic data like:
        1. if a student solves 50 questions a day then his study hours can't be less than 3. so study hours should be more than or equal to (3/60)*numberOfQue.
        2. total number of hours must be less than 24.
    returns x and y after cleaning

    """
    df = pd.read_csv('trainingSet.csv')
    rx = df.to_numpy()[:, 1:-2] #(500,8)
    y = df.to_numpy()[:,-2] #(500)
    
    for i in range(len(rx)):
        # try exception was used bcoz we are iterating 500 times (i = 0 to 499), while also deleting items from rx, so index will be out of range somewhere
        try:
            #remove element if student have less study hours then it would take to solve questions (at 3minutes per que) 
            #or if sum of daily activities is less than 24
            if (rx[i, 0] <= (3/60)*rx[i,3]) | ((rx[i,0] + rx[i,1] + rx[i,2]) >= 23):
                rx = np.delete(rx, i, axis=0)
                y = np.delete(y, i)
        except:
            pass
        
    return rx, y

def rescaled_set():
    """
    returns rescaled training(cleaned) data using z-scale normalization 
    """
    x = clean_data()[0] #(395,9)
    mu = np.mean(x, 0)
    std = np.std(x, 0)
    
    for i in range(len(x)):
        x[i] = (x[i] - mu)/std

    return x, mu, std

def getGradient(x, y, w, b):
    """
    get gradient of both w and b
    """
    grw, grb = 0,0

    for i in range(len(x)):
        #regularization done in grw, if lambda = nonzero
        grw += ((np.dot(w,x[i]) + b - y[i])*x[i] + lembda*w)
        grb += (np.dot(w,x[i]) + b - y[i])

    return grw/len(x), grb/len(x)

def get_cost(x,y,w,b):
    cost = 0
    moe = 0
    #cost calc
    for i in range(len(x)):
        cost += ((np.dot(w, x[i]) + b - y[i])**2)
    #moe calc on seen data
    for i in range(len(y)):
        moe += abs((np.dot(w,x[i]) + b) - y[i])
    return cost/(2*len(y)), moe/len(y)

def unseen_moe(w,b, mu, std):
    #getting data
    df = pd.read_csv('testSet.csv')
    rx = df.to_numpy()[:, 1:-2] #(50,9)
    y = df.to_numpy()[:,-2] #(50)
    return get_moe(rx, y, w,b, mu, std)

def get_moe(rx,y,w,b, mu, std):
    moe = 0
    #rescaling
    for i in range(len(rx)):
        rx[i] = (rx[i] - mu)/std

    #moe calc
    for i in range(len(y)):
        moe += abs((np.dot(w,rx[i]) + b) - y[i])
    return moe/len(y)

def train(mu, std):
    x = rescaled_set()[0]
    y = clean_data()[1]
    W = np.zeros(len(x[0]))
    B = 0
    for i in range(iteration):
        tempw = W - alpha*getGradient(x,y,W,B)[0]
        tempb = B - alpha*getGradient(x,y,W,B)[1]
        W,B = tempw, tempb
        if i%1000 == 0:
            print("Cost:", get_cost(x,y,W,B)[0], "MOE(unseen):", unseen_moe(W,B, mu, std), "MOE(seen):", get_cost(x,y,W,B)[1], "at iteration:", i)
    return W,B

def prediction(w,b, mu, std):
    n = int(input("Number of predictions you want to make: "))
    print("Great! let's do it\n")
    #ask n times
    for i in range(n):
        # Input prompts
        try:
            study_hours = float(input("Study hours/day including classes: "))
            sleep_hours = float(input("Sleep hours/day: "))
            screen_time = float(input("Screen time/day: "))
            questions_solved = int(input("Questions solved/day: "))
            avg_muthi = int(input("Avg frequency of a bad habit/week: "))
            junk_food = int(input("Junk food/week: "))
            classes_attended = int(input("Classes attended out of last 7: "))
            mock_avg = float(input("Average percentage marks of last 3 mocks: "))
            if mock_avg > 100:
                print("Percentage should be between 0-100")
                input("Press any key to exit")
            elif (study_hours + sleep_hours + screen_time) >= 24:
                print("Sum of hours can't be more than 24")
                input("Press any key to exit")
                sys.exit()
            elif avg_muthi > 14:
                print("That's too much of bad habit")
                input("Press any key to exit")
                sys.exit()
            elif classes_attended > 7:
                print("You can't attend ", classes_attended, " classes if only 7 happened")
                input("Press any key to exit")
                sys.exit()
            else:
                # Combine into feature array and also normalize
                x = (np.array([
                    study_hours,
                    sleep_hours,
                    screen_time,
                    questions_solved,
                    avg_muthi,
                    junk_food,
                    classes_attended,
                    mock_avg
                ]) - mu)/std
                score = np.dot(w,x) + b
                scor = (score/175)*100
                if scor >= 95:
                    scr = 95
                else:
                    scr = scor
                print(str(scr) + "%\ chances of u getting into IIT")
                if (scr>=65):
                    print("Ho jaayega ig, keep it up")
                elif (scr<=65 and scr>=50):
                    print("Chances achi h, but improve kar")
                else:
                    print("you are cooked, give up krde")
        except:
            sys.exit()
    p = input("Press any key to exit")

if __name__ == "__main__":
    print("...#### WELCOME TO PREPARATION SCORE PREDICTOR ####...")
    print("Learning from data...")
    #get mu and std of training set to use everywhere
    MU, STD = rescaled_set()[1], rescaled_set()[2]
    #get w and b after training
    xxx = int(input("Want to train from scatch? 0/1: "))
    if xxx == 1:
        w,b = train(MU, STD)
    elif xxx == 0:
        w,b = weights, bias
    else:
        print("0 ya 1 enter krni thi.")
        exit
    print("W:", w, "B:", b)
    print("Training Done successfuly ! \n")
    #ask for inputs to predict
    prediction(w,b, MU, STD)