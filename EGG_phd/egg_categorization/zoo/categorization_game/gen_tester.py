from random import shuffle
import numpy as np

def format_list(lst):
    if isinstance(lst, list):
        return "["+" ".join(format_list(item) for item in lst)+"]"
    else:
        return "'"+str(lst)+"'"

size=30
ct1=-1
a=[]
tot=[]
for i in range(size):
    ct1+=1
    ct2=size-1
    b=[]
    for j in range(size):
        ct2+=1
        b.append("{0:03}-{1:03}-{2:03}-{3:03}".format(ct1,ct1,ct2,ct2))
    a.append(b)
    tot.extend(b)
#print(format_list(a))

size=30
ct1=-1
a=[]
tot=[]
for i in range(size):
    ct1+=1
    b=[]
    for j in range(size):
        b.append("{0:03}-{1:03}-{2:03}-{3:03}".format(ct1,ct1,ct1,ct1))
    a.append(b)
    tot.extend(b)
#print(format_list(a))

size=30
ct1=-1
a=[]
for i in range(size):
    b=[]
    for j in range(size):
        ct1+=1
        b.append("{0:03}-{1:03}-{2:03}-{3:03}".format(ct1,ct1,ct1,ct1))
    a.append(b)
#print(format_list(a))

shuffle(tot)
size=30
ct1=-1
a=[]
for i in range(size):
    b=[]
    for j in range(size):
        ct1+=1
        b.append(tot[ct1])
    a.append(b)
#print(format_list(a))

def define_points_eqd(num_x):
    return list(map(lambda a: tuple(a), np.mgrid[0:num_x[0]:1, 0:num_x[1]:1].reshape(2,-1).T))

def distance_mht(p1, p2, w):
    dist = 0
    for i in range(len(p1)):
        if dist == 0:
            dist = w[i] * abs(p1[i] - p2[i])
        else:
            dist = max(dist,w[i] * abs(p1[i] - p2[i]))
    return (dist)

def distance_ecl(p1, p2, w):
    dist = 0
    for i in range(len(p1)):
        dist += w[i] * (p1[i] - p2[i]) * (p1[i] - p2[i])
    return sqrt(dist)

def similarity(p1, p2, w, c):
    return distance_mht(p1, p2, w)

def compute_similarity_matrix(p_list, c):
    sim_mat = {}
    for p1 in p_list:
        sim_lin = []
        for p2 in p_list:
            sim_lin.append((p2, similarity(p1, p2, [1,1], c)))
        sim_mat[p1] = sim_lin
    return sim_mat

def get_quads_divisions(size, dist):
    eqd = define_points_eqd(size)
    mat = compute_similarity_matrix(eqd,1)
    a = np.zeros(size)
    new_no = 1
    to_check = []
    counter = -1
    for (point,_) in np.ndenumerate(a):
        counter += 1
        sett = False
        for check in to_check:
            if mat[check][counter][1] <= dist and not sett:
                a[point] = a[check]
                sett = True
        if not sett:
            a[point] = new_no
            to_check.append(point)
            new_no += 1
    quads = {}
    for (point,score) in np.ndenumerate(a):
        if score not in quads:
            quads[score] = [point]
        else:
            quads[score].append(point)
    return quads, a

q, a = get_quads_divisions((20,20),0)
#print(q)
print(a)
