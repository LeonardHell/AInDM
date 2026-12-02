import math
import numpy as np
import json
import matplotlib.pyplot as plt
import copy
from scipy.spatial import ConvexHull
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

GROUP_MODES = ("snake", "random", "best_vs_best")
KNOCKOUT_MODES = ("best_vs_best", "random", "best_vs_worst")
ns = [4, 8, 16, 32, 64]
list_hyper_parameters = ["num_games", "predictability", "strongest_prob"]


def LoadData(name):
    """ Load data from simulation """
    
    with open(name, "r") as file:
        data = json.load(file)
    return data

data = LoadData("Project_2/tournament_results_n_(4, 8, 16, 32, 64)_100000.txt") #results,(n), x , Gr-mode, QperG, KO-mode, probabilities
robust_data = LoadData("Project_2/ROBUST(500)_tournament_results_n_(4, 16)_3000.txt")

def Probabilities(x,Grmode,KOmode, QperG = 2,n=16):
    x_prob = data[str(n)]["results"][str(x)][Grmode][str(QperG)][KOmode]
    return x_prob

def ProbStrongest(probs):
    sum_1 = 0
    for i in range(len(probs)):
        sum_1 += 1/((i+1))*probs[i]
    return sum_1

def NumberofGames(x,n=16,QperG = 2):
    sum1 = 0
    sum_2 = 0
    sum_3 = 0
    for i in range(x):
        sum1 += 2**i
    for j in range(int(n/2**x*QperG)):
        sum_2 += j
    #for j in range(n):
    #    sum_3 += j
    #NumbonlyGroup = sum_3
    return (sum1 + (2**x)/QperG*sum_2) #,NumbonlyGroup

def Predictability(n, probs):
    distribution = probs
    return np.var(distribution)*n

def det_hyper_params(results, robust=False,lamb=0.2) -> dict:
    evaluation = copy.deepcopy(results)
    robust_worst_eval = copy.deepcopy(results)
    robust_std_eval = copy.deepcopy(results)
    if robust:
        n_values = [4, 16]
    else:
        n_values = ns
    for n in n_values:
        for x in range(int(np.log2(n)) + 1):
            for Grmode in GROUP_MODES:
                for i in range(x+1):
                    QperG = 2**(i)
                    for KOmode in KNOCKOUT_MODES:
                        if robust:
                            strongprob,pred,ngames=evaluation["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]["strongest_prob"], evaluation["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]["predictability"],evaluation["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]["num_games"]
                            robust_worst_eval["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode] = {"num_games":ngames, "predictability":pred[2], "strongest_prob":-strongprob[2]}
                            robust_std_eval["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode] = {"num_games":ngames, "predictability":pred[0]-lamb*pred[1]**2, "strongest_prob":-(strongprob[0]-lamb*strongprob[1]**2)}
                        else:
                            probs, tension = evaluation["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]
                            num_g = NumberofGames(x, n, QperG)
                            evaluation["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode] = {"probs":probs, "num_games":num_g, "predictability":tension/num_g, "strongest_prob":-ProbStrongest(probs)}
    if robust:
        return robust_worst_eval, robust_std_eval
    else:
        return evaluation

evaluation = det_hyper_params(data)

def norm_hyp_param(evaluation) -> dict:
    norm_dict = copy.deepcopy(evaluation)
    for n in ns:
        ranges, _ = Criterion_Space(n)
        for x in range(int(np.log2(n)) + 1):
            for Grmode in GROUP_MODES:
                for i in range(x+1):
                    QperG = 2**(i)
                    for KOmode in KNOCKOUT_MODES:
                        for i, hyp_param in enumerate(list_hyper_parameters):
                            value = norm_dict["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode][hyp_param]
                            norm_i = (value-ranges[i][0])/(ranges[i][1]-ranges[i][0])
                            norm_dict["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode][hyp_param] = norm_i
    return norm_dict


def Pareto_dom (n,para_results,d=evaluation):
    """return True if param_results is Pareto dominant regarding the three goals and False if not"""
    for x in range(int(np.log2(n)) + 1):
            for Grmode in GROUP_MODES:
                for i in range(x+1):
                    QperG = 2**(i)
                    for KOmode in KNOCKOUT_MODES:
                        test_para = d["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]
                        #if test_para["num_games"]<= para_results["num_games"] and np.round(test_para["strongest_prob"],sharp)>=np.round(para_results["strongest_prob"],sharp) and np.round(test_para["predictability"],sharp)<=np.round(para_results["predictability"],sharp):
                        if (
                            test_para["num_games"] <= para_results["num_games"]
                            and test_para["strongest_prob"] <= para_results["strongest_prob"]
                            and test_para["predictability"] <= para_results["predictability"]
                            and (
                                test_para["num_games"] < para_results["num_games"]
                                or test_para["strongest_prob"] < para_results["strongest_prob"]
                                or test_para["predictability"] < para_results["predictability"]
                            )
                        ):
                            # So if test_para dominates param_results for all three goals
                            return False
    #No dominant parameter set found
    return True

def Pareto_Front (n,d=evaluation):
    Pareto_front = copy.deepcopy(d["results"][str(n)])
    Pareto_front_parameters=[]
    for x in range(int(np.log2(n)) + 1):
        for Grmode in GROUP_MODES:
            for i in range(x+1):
                QperG = 2**(i)
                for KOmode in KNOCKOUT_MODES:
                    param = Pareto_front[str(x)][Grmode][str(QperG)][KOmode]
                    if not Pareto_dom(n,param,d):
                        del Pareto_front[str(x)][Grmode][str(QperG)][KOmode]
                    else:
                        Pareto_front_parameters.append([[str(x)],[Grmode],[str(QperG)],[KOmode]])
                    if Pareto_front[str(x)][Grmode][str(QperG)]=={}:
                        del Pareto_front[str(x)][Grmode][str(QperG)]
                    if Pareto_front[str(x)][Grmode]=={}:
                        del Pareto_front[str(x)][Grmode]
                    if Pareto_front[str(x)]=={}:
                        del Pareto_front[str(x)]
    return Pareto_front,Pareto_front_parameters

def Len_of_data(d):
    total_probs = 0
    for x_dict in d.values():
        for gr_dict in x_dict.values():
            for q_dict in gr_dict.values():
                for ko_dict in q_dict.values():
                    total_probs += 1
    return total_probs

#print(Pareto_Front(4)[0].values())
#print(Len_of_data(Pareto_Front(32)[0]))
#print(Len_of_data(data["results"]["32"]))

def Plotdata(function):
    x = np.array([1,2,3,4])
    y1a = [function(i, "snake", "best_vs_best") for i in x]
    y1b = [function(i, "random", "best_vs_best") for i in x]
    y1c = [function(i, "best_vs_best", "best_vs_best") for i in x]
    y2a = [function(i, "snake", "random") for i in x]
    y2b = [function(i, "random", "random") for i in x]
    y2c = [function(i, "best_vs_best", "random") for i in x]
    y3a = [function(i, "snake", "best_vs_worst") for i in x]
    y3b = [function(i, "random", "best_vs_worst") for i in x]
    y3c = [function(i, "best_vs_best", "best_vs_worst") for i in x]

    plt.plot(x, y1a, label="best vs best",linestyle="--",color = "blue")
    plt.plot(x, y1b, label="best vs best",linestyle="-",color = "blue")
    plt.plot(x, y1c, label="best vs best",linestyle="-.",color = "blue")
    plt.plot(x, y2a,label = "random",linestyle="--",color = "green")
    plt.plot(x, y2b,label = "random",linestyle="-",color = "green")
    plt.plot(x, y2c,label = "random",linestyle="-.",color = "green")
    plt.plot(x, y3a, label = "best_vs_worst",linestyle="--",color = "red")
    plt.plot(x, y3b, label = "best_vs_worst",linestyle="-",color = "red")
    plt.plot(x, y3c, label = "best_vs_worst",linestyle="-.",color = "red")

    # Add labels and title
    plt.xlabel("X values")
    plt.ylabel(str(function))
    plt.title(str(function))
    plt.legend()
    # Display plot
    plt.show()
#Plotdata(ProbStrongest)
#Plotdata(Predictability)

def Plot_Pareto(n,d=evaluation):
    Pareto_front = Pareto_Front(n, d)[0]
    num_games = []
    strongest_prob = []
    predictability = []
    for x_dict in Pareto_front.values():
        for gr_dict in x_dict.values():
            for q_dict in gr_dict.values():
                for ko_dict in q_dict.values():
                    num_games.append(ko_dict["num_games"])
                    strongest_prob.append(ko_dict["strongest_prob"])
                    predictability.append(ko_dict["predictability"])
    x,y,z=num_games, predictability, strongest_prob
    z=list(-np.array(z))
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(
        x,
        y,
        z,
        color="red",
        alpha=0.3,
        edgecolor="red",
        linewidth=0.5,
    )
    ax.scatter(x, y, z, color="darkred", s=20)
    ax.set_xlabel("$f_{NG}$", fontsize=16)
    ax.set_ylabel("$f_{Pr}$", fontsize=16)
    ax.set_zlabel("$f_{FG}$", fontsize=16)
    ax.set_zlim(np.min(z),np.max(z))
    ax.set_ylim(np.min(y),np.max(y))
    ax.set_title(f"Pareto Front for n={n}")
    fig.tight_layout()
    plt.show()
    return fig, ax

def Criterion_Space(n,d=evaluation,plotcritspace=False):
    """
    Plots the criterion space of our data as a scatterplot and returns the range
    """
    points = []
    for x in range(int(np.log2(n)) + 1):
        for Grmode in GROUP_MODES:
            for i in range(x+1):
                QperG = 2**(i)
                for KOmode in KNOCKOUT_MODES:
                    datadict = d["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]
                    points.append([datadict["num_games"],datadict["predictability"],datadict["strongest_prob"]])
    x = [point[0] for point in points]
    y = [point[1] for point in points]
    z = [point[2] for point in points]
    ranges =[(np.min(x),np.max(x)),(np.min(y),np.max(y)),(np.min(z),np.max(z))]
    if plotcritspace:
        z = list(-np.array(z))
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        hull = ConvexHull(np.column_stack((x, y, z)))
        faces = [np.column_stack((x, y, z))[simplex] for simplex in hull.simplices]
        mesh = Poly3DCollection(
            faces,
            alpha=0.2,
            facecolors='#79B7B0',
            edgecolors='#397F79'
            )
        ax.add_collection3d(mesh)
        ax.scatter(x, y, z,color="#34495E")
        ax.set_xlabel("$f_{NG}$", fontsize=16)
        ax.set_ylabel("$f_{Pr}$", fontsize=16)
        ax.set_zlabel("$f_{FG}$", fontsize=16)
        ax.set_title(f"Objective space for n={n}")
        ax.set_zlim(np.min(z),np.max(z))
        ax.set_ylim(np.min(y),np.max(y))
        plt.show()
    return ranges,points

def Weighted_Sum(lam1,lam2,n):
    """ Returns the minimum of the weighted sum as parameters and value
     Args
      lam1 : weights number of games
      lam2 : weights predictability
      """
    if not (0 < lam1 < 1) or not (0 < lam2 < 1) or not (lam1 + lam2 < 1):
        raise ValueError("lam1 and lam2 must each be >0 and <1, and their sum must be <1")
    def Objective(dict):
        lam3 = 1-lam1-lam2
        return lam1*dict["num_games"]+lam2*dict["predictability"]+lam3*dict["strongest_prob"]
    
    d = norm_eval["results"][str(n)]
    minOb = None
    Front_parameters = []
    for x in range(int(np.log2(n))+1):
        for Grmode in GROUP_MODES:
            for i in range(x+1):
                QperG = 2**(i)
                for KOmode in KNOCKOUT_MODES:
                    #print(Objective(prob,x,n,QperG))
                    obje = Objective(d[str(x)][Grmode][str(QperG)][KOmode])
                    if minOb == None:
                        minOb = obje
                        Front_parameters =[[str(x)],[Grmode],[str(QperG)],[KOmode]]
                        values = d[str(x)][Grmode][str(QperG)][KOmode]
                    elif obje < minOb:
                        minOb = obje
                        Front_parameters =[[str(x)],[Grmode],[str(QperG)],[KOmode]]
                        values = d[str(x)][Grmode][str(QperG)][KOmode]
                    elif obje == minOb:
                        Front_parameters.append([[str(x)],[Grmode],[str(QperG)],[KOmode]])
                        values.append(d[str(x)][Grmode][str(QperG)][KOmode])
                                   
    return (Front_parameters,minOb,values)

def Weighted_Sum_Output(lam1,lam2,n):
    Objective = 0

    min_params, min_value = min_param("num_games", n)
    lam1 = lam1*min_value
    Objective += min_value

    min_params, min_value = min_param("predictability", n)
    lam2 = lam2*min_value
    Objective += min_value

    min_params, min_value = min_param(list_hyper_parameters[2], n)
    Objective += abs(min_value)
    
    lam1,lam2 = lam1/Objective,lam2/Objective
    
    return None

def min_param(param: str, n: int):
    """return the parameter set that minimizes the given hyperparameter"""
    min_value = None
    min_parameters = []
    for x in range(int(np.log2(n)) + 1):
        for Grmode in GROUP_MODES:
            for i in range(x+1):
                QperG = 2**(i)
                for KOmode in KNOCKOUT_MODES:
                    params = evaluation["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]
                    if min_value is None or params[param] < min_value:
                        min_value = params[param]
                        min_parameters = [[str(x)], [Grmode], [str(QperG)], [KOmode]]
                    elif params[param] == min_value:
                        min_parameters.append([[str(x)], [Grmode], [str(QperG)], [KOmode]])
    return (min_parameters, min_value)

def max_param(param: str, n: int):
    """return the parameter set that maximizes the given hyperparameter"""
    max_value = None
    max_parameters = []
    for x in range(int(np.log2(n)) + 1):
        for Grmode in GROUP_MODES:
            for i in range(x+1):
                QperG = 2**(i)
                for KOmode in KNOCKOUT_MODES:
                    params = evaluation["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]
                    if max_value is None or params[param] > max_value:
                        max_value = params[param]
                        max_parameters = [[str(x)], [Grmode], [str(QperG)], [KOmode]]
                    elif params[param] == max_value:
                        max_parameters.append([[str(x)], [Grmode], [str(QperG)], [KOmode]])
    return (max_parameters, max_value)

norm_eval = norm_hyp_param(evaluation)

def epsilon_constraint(epsilon:list, n:int, d=norm_eval):
    """
    Epsilon constraint
    Give Vektor of limits leaving one entry equal to None
    """
    idx = epsilon.index(None)
    missing_parameter = list_hyper_parameters[idx]
    epsilon_possible = copy.deepcopy(d["results"][str(n)])
    min_j = None
    parameters = None
    bindingness = copy.copy(epsilon)
    for x in range(int(np.log2(n)) + 1):
        for Grmode in GROUP_MODES:
            for i in range(x+1):
                QperG = 2**(i)
                for KOmode in KNOCKOUT_MODES:
                    params = epsilon_possible[str(x)][Grmode][str(QperG)][KOmode]
                    if any(params[list_hyper_parameters[i]] > eps for i, eps in enumerate(epsilon) if eps is not None):
                        continue #del epsilon_possible[str(x)][Grmode][str(QperG)][KOmode]
                    else:
                        if min_j == None:
                            min_j = params[missing_parameter]
                            parameters = [str(x), Grmode, str(QperG), KOmode]
                            for i, eps in enumerate(epsilon):
                                if not eps == None:
                                    if eps == params[list_hyper_parameters[i]]:
                                        bindingness[i] = True
                                    else:
                                        bindingness[i] = False
                        else:
                            if min_j == params[missing_parameter]:
                                bind_2 = copy.copy(epsilon)
                                parameters.append([str(x), Grmode, str(QperG),KOmode])
                                for i, eps in enumerate(epsilon):
                                    if not eps == None:
                                        if eps == params[list_hyper_parameters[i]]:
                                            bind_2[i] = True
                                        else:
                                            bind_2[i] = False
                                bindingness.append(bind_2)
                            if min_j > params[missing_parameter]:
                                min_j = params[missing_parameter]
                                parameters = [str(x), Grmode, str(QperG),KOmode]
                                bind_3 = copy.copy(epsilon)
                                for i, eps in enumerate(epsilon):
                                    if not eps == None:
                                        if eps == params[list_hyper_parameters[i]]:
                                            bind_3[i] = True
                                        else:
                                            bind_3[i] = False
                                bindingness = bind_3
  
    if parameters == None:
        print("Impossible epsilon values")
        return None
    else:
        return min_j, parameters, bindingness

def goal_programming(goals, n, weights = [1/3, 1/3, 1/3]):
    """ 
    goals = [NumGames,Predictabil,Strongest Proba]
    weights = analog
    """
    dict = copy.deepcopy(norm_eval["results"][str(n)])
    parameters = []
    hyper_params = []
    min_value = None
    def goal_function(params):
        value = 0
        for i in range(len(goals)):
            value += weights[i]*abs(goals[i]-params[list_hyper_parameters[i]])
        return value
    for x in range(int(np.log2(n)) + 1):
        for Grmode in GROUP_MODES:
            for i in range(x+1):
                QperG = 2**(i)
                for KOmode in KNOCKOUT_MODES:
                    hyp_params = dict[str(x)][Grmode][str(QperG)][KOmode]
                    value = goal_function(hyp_params)
                    if min_value == None:
                        min_value = value
                        parameters = [str(x),Grmode,str(QperG),KOmode]
                        hyper_params = [hyp_params]
                    else:
                        if min_value == value:
                            parameters.append([str(x),Grmode,str(QperG),KOmode])
                            hyper_params.append(hyp_params)
                        if min_value > value:
                            min_value = value
                            parameters = [str(x),Grmode,str(QperG),KOmode]
                            hyper_params = [hyp_params]
    return min_value, hyper_params, parameters

def norm_goals(goals, n):
    ranges, _ = Criterion_Space(n)
    norm_goals_ = []
    for i, goal in enumerate(goals):
        norm_goal = (goal - ranges[i][0])/(ranges[i][1] - ranges[i][0])
        norm_goals_.append(norm_goal)
    return norm_goals_

def STDS(data):
    stds = {"4": {"predictability": [], "strongest_prob": []}, "16": {"predictability": [], "strongest_prob": []}}
    for n in [4,16]:
        for x in range(int(np.log2(n)) + 1):
            for Grmode in GROUP_MODES:
                for i in range(x+1):
                    QperG = 2**(i)
                    for KOmode in KNOCKOUT_MODES:
                        strongprob,pred =data["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]["strongest_prob"][1], data["results"][str(n)][str(x)][Grmode][str(QperG)][KOmode]["predictability"][1]
                        stds[str(n)]["predictability"].append(pred)
                        stds[str(n)]["strongest_prob"].append(strongprob)
    return stds

rob_worst_eval,rob_std_eval_lamb02 = det_hyper_params(robust_data,robust=True,lamb=0.2)
_,rob_std_eval_lamb5 = det_hyper_params(robust_data,robust=True,lamb=0.5)
print(Criterion_Space(16,rob_std_eval_lamb5)[0])
param =epsilon_constraint([30, None,-0.32], 16, rob_worst_eval)[1]
print(param)
print(rob_worst_eval["results"][str(16)][str(param[0])][str(param[1])][str(param[2])][str(param[3])])
#print(Plot_Pareto(16,rob_worst_eval))
# Plot Criterion space
stds = STDS(robust_data)
print(stds["16"])
plt.hist(stds["16"]["predictability"], bins=100, range=(0, 1), edgecolor="blue",label="Predictability")
plt.hist(stds["16"]["strongest_prob"], bins=100, range=(0, 1), edgecolor="orange",label="Strongest Probability")
plt.xlim(0,0.2)
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.title("Histogram of Standard Deviation values for n=16")
plt.legend()
plt.show()
"""
for n in ns:
    Criterion_Space(n,True)


# Plot Efficient Pareto Frontier

for n in ns:
    Plot_Pareto(n)


for n in ns:
    for i, hyp in enumerate(list_hyper_parameters):
        #print(f"{n} & ")
        print(f"& [{min_param(hyp, n)[1]:.3f}, {max_param(hyp, n)[1]:.3f}] ")


# Print Weighted sums

lam1 = 1/3
lam2 = 1/2
for n in ns:
    para,minob,values = Weighted_Sum(lam1,lam2,n)
    values_og = evaluation["results"][str(n)][str(*para[0])][str(*para[1])][str(*para[2])][str(*para[3])]
    #print(f"Obtained minimum for n = {n} is {minob:.2f} with numgam = {values['num_games']:.2f} tension = {values['predictability']:.2f} strongprob = {values['strongest_prob']:.2f} and respective parameters: {para}")
    #print("og values :", values_og)
    #print(values_og[list_hyper_parameters[0]])
    for i in [1,3]:
        if para[i] == ["best_vs_best"]:
            para[i] = ["best-vs-best"]
        if para[i] == ["best_vs_worst"]:
            para[i] = ["best-vs-worst"]
    print("($\\frac{1}{3}$,$\\frac{1}{2}$,$\\frac{1}{6}$)", f"& ${n}$ & ${str(*para[0])}$ & {str(*para[1])} & ${str(*para[2])}$ & {str(*para[3])} & ${values_og[list_hyper_parameters[0]]}$ & ${values_og[list_hyper_parameters[1]]:.3f}$ & ${-values_og[list_hyper_parameters[2]]:.3f}$ \\\\ \hline")
"""
# Epsilon Constraint
"""
list_of_epsilons = [[[5, 0.325, None], [5, None, -0.7]], [[11, 0.29, None], [11, None, -0.53]], [[35, 0.25, None],[35, None, -0.4]], [[75, 0.22, None], [75, None, -0.3]], [[175, 0.2, None], [175, None, -0.22]]]
for k, n in enumerate(ns):
    for j in [0,1]:
        eps = copy.copy(list_of_epsilons[k][j])
        for i, value in enumerate(eps):
            if value == None:
                eps[i] = 0
        eps = norm_goals(eps,n)
        if j == 0:
            eps[2] = None
        else:
            eps[1] = None
        #print(list_of_epsilons[k][j])
        minobj,para,bindin = epsilon_constraint(eps,n)
        values_og = evaluation["results"][str(n)][str(para[0])][str(para[1])][str(para[2])][str(para[3])]
    #print(f"Obtained minimum for n = {n} is {minob:.2f} with numgam = {values['num_games']:.2f} tension = {values['predictability']:.2f} strongprob = {values['strongest_prob']:.2f} and respective parameters: {para}")
    #print("og values :", values_og)
    #print(values_og[list_hyper_parameters[0]])
        for i in [1,3]:
            if para[i] == "best_vs_best":
                para[i] = "best-vs-best"
            if para[i] == "best_vs_worst":
                para[i] = "best-vs-worst"
        string_eps = copy.copy(list_of_epsilons[k][j])
        for i,eps in enumerate(string_eps):
            if eps == None:
                string_eps[i] = "-"
        if j == 1:
            string_eps[2] = -string_eps[2]
        string_eps = str(string_eps)
        print(f"({string_eps}) & ${n}$ & ${str(para[0])}$ & {str(para[1])} & ${str(para[2])}$ & {str(para[3])} & ${values_og[list_hyper_parameters[0]]}$ & ${values_og[list_hyper_parameters[1]]:.3f}$ & ${-values_og[list_hyper_parameters[2]]:.3f}$ \\\\ \hline")
"""
# Goal Programming
"""
goals = [[5, 0.32, -0.7], [10, 0.25, -0.56], [22, 0.18, -0.44], [50, 0.13, -0.34], [120, 0.1, -0.26]]

for i, n in enumerate(ns):
    norm_goals_ = norm_goals(goals[i], n)
    min_value, hyper_params, parameters = goal_programming(norm_goals_,n)
    values_og = evaluation["results"][str(n)][str(parameters[0])][str(parameters[1])][str(parameters[2])][str(parameters[3])]
    for j in [1,3]:
        if parameters[j] == "best_vs_best":
            parameters[j] = "best-vs-best"
        if parameters[j] == "best_vs_worst":
            parameters[j] = "best-vs-worst"
    print(f"({goals[i][0]}, {goals[i][1]}, {-goals[i][2]}) & ${n}$ & ${parameters[0]}$ & {parameters[1]} & ${parameters[2]}$ & {parameters[3]} & ${values_og[list_hyper_parameters[0]]:.0f}$ & ${values_og[list_hyper_parameters[1]]:.3f}$ & ${-values_og[list_hyper_parameters[2]]:.3f}$ & ${min_value:.3f}$ \\\\ \hline")
#print(goal_programming([0.5, 0.1, -0.2], [0.5, 0.25, 0.25], 32))
"""

#Validation
"""
val = copy.deepcopy(evaluation["results"]["4"]["0"])
for hyp_param in list_hyper_parameters:
    for Grmode in GROUP_MODES:
        for KOmode in KNOCKOUT_MODES:
            value = val[Grmode]["1"][KOmode][hyp_param]
            print(f"{hyp_param}: {value:.3f}")
"""

#Robustness
"""
n = 16
list_of_epsilons_r = [[30, 0.42, None], [30, None, -0.32]]
for j in [0,1]:
    minobj,para,bindin = epsilon_constraint(list_of_epsilons_r[j], n, rob_std_eval)
    values = rob_std_eval["results"][str(n)][str(para[0])][str(para[1])][str(para[2])][str(para[3])]

    for i in [1,3]:
        if para[i] == "best_vs_best":
            para[i] = "best-vs-best"
        if para[i] == "best_vs_worst":
            para[i] = "best-vs-worst"
    string_eps = copy.copy(list_of_epsilons_r[j])
    for i,eps in enumerate(string_eps):
        if eps == None:
            string_eps[i] = "-"
    if j == 1:
        string_eps[2] = -string_eps[2]
    string_eps = str(string_eps)
    print(f"({string_eps}) & ${n}$ & ${str(para[0])}$ & {str(para[1])} & ${str(para[2])}$ & {str(para[3])} & ${values[list_hyper_parameters[0]]}$ & ${values[list_hyper_parameters[1]]:.3f}$ & ${-values[list_hyper_parameters[2]]:.3f}$ \\\\ \hline")
"""
rob_worst_eval,rob_std_eval_lamb5 = det_hyper_params(robust_data,robust=True,lamb=5)
_,rob_std_eval_lamb02 = det_hyper_params(robust_data,robust=True,lamb=0.2)

n = 16
list_of_epsilons_r = [[40, 0.25, None], [40, None, -0.39]]
for d in [rob_std_eval_lamb5,rob_std_eval_lamb02]:
    for j in [0,1]:
        minobj,para,bindin = epsilon_constraint(list_of_epsilons_r[j], n, d)
        values = d["results"][str(n)][str(para[0])][str(para[1])][str(para[2])][str(para[3])]

        for i in [1,3]:
            if para[i] == "best_vs_best":
                para[i] = "best-vs-best"
            if para[i] == "best_vs_worst":
                para[i] = "best-vs-worst"
        string_eps = copy.copy(list_of_epsilons_r[j])
        for i,eps in enumerate(string_eps):
            if eps == None:
                string_eps[i] = "-"
        if j == 1:
            string_eps[2] = -string_eps[2]
        string_eps = str(string_eps)
        print(f"({string_eps}) & ${n}$ & ${str(para[0])}$ & {str(para[1])} & ${str(para[2])}$ & {str(para[3])} & ${values[list_hyper_parameters[0]]}$ & ${values[list_hyper_parameters[1]]:.3f}$ & ${-values[list_hyper_parameters[2]]:.3f}$ \\\\ \hline")
