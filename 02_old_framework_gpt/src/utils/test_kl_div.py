import numpy as np
from scipy.special import rel_entr
from scipy.special import kl_div
from scipy.stats import entropy
from scipy.special import softmax


def kl_divergence(a, b):
    return sum(a[i] * np.log(a[i]/b[i]) for i in range(len(a)))


n1 = [0.05, 0.7, 0.1, 0.1, 0.05]
n2 = [0.05, 0.1, 0.65, 0.1, 0.1]
n3 = [0.05, 0.1, 0.6, 0.15, 0.1]
n4 = [0.05, 0.1, 0.65, 0.1, 0.1]
t = [0.1, 0.15, 0.6, 0.1, 0.05]

n01 = [0.225, 0.2, 0.35, 0.225]
n02 = [0.2,0.2,0.4,0.2]
n03 = [0.2, 0.2, 0.3, 0.3]
n04 = [0.2,0.2,0.4,0.2]
t01 = [0.1,0.15,0.25,0.5]

t2 = [0.1, 0.1, 0.6, 0.1, 0.1]


kl_1 = kl_divergence(n01, t01)
kl_2 = kl_divergence(n02, t01)
kl_3 = kl_divergence(n03, t01)
kl_4 = kl_divergence(n04, t01)


kl_1_s = sum(kl_div(n1, t))
kl_2_s = sum(rel_entr(n2, t))
kl_3_s = sum(rel_entr(n3, t))
kl_4_s = sum(rel_entr(n4, t))

print(kl_1)
#print(kl_1_s)
print(kl_2)
#print(kl_2_s)
print(kl_3)
#print(kl_3_s)
print(kl_4)
#print(kl_4_s)

CE = (1/4)*(kl_1+kl_2+kl_3+kl_4)

print("-----")
print(f"CE: {CE}")
print("-----")

scenario_1 = [kl_1, kl_2]
scenario_2 = [kl_1, kl_1, kl_1, kl_1]
scenario_3 = [kl_1, kl_2, kl_2, kl_2, kl_2, kl_2, kl_2, kl_2]


sscenario_1 = softmax([kl_1, kl_2])
sscenario_2 = softmax([kl_1, kl_2, kl_2, kl_2])
sscenario_3 = softmax([kl_1, kl_2, kl_2, kl_2, kl_2, kl_2, kl_2, kl_2])

print('*'*50)
print(f"CE scenario 1: {(1/len(scenario_1))*sum(scenario_1)}")
print(f"CE scenario 2: {(1/len(scenario_2))*sum(scenario_2)}")
print(f"CE scenario 3: {(1/len(scenario_3))*sum(scenario_3)}")
print('*'*50)
print(f"CE scenario 1: {(1/4)*sum(scenario_1)}")
print(f"CE scenario 2: {(1/4)*sum(scenario_2)}")
print(f"CE scenario 3: {(1/4)*sum(scenario_3)}")
print('*'*50)
print(f"softmax CE scenario 1: {(1/len(sscenario_1))*sum(sscenario_1)}")
print(f"softmax CE scenario 2: {(1/len(sscenario_2))*sum(sscenario_2)}")
print(f"softmax CE scenario 3: {(1/len(sscenario_3))*sum(sscenario_3)}")
print('*'*50)
print(f"softmax scenario 1: {sscenario_1}")
print(f"softmax scenario 2: {sscenario_2}")
print(f"softmax scenario 3: {sscenario_3}")

print(kl_divergence(n1, n2))
