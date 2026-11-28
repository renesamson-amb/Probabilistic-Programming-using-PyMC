#!/usr/bin/python

'''
We have the csv data showing the messaging patterns of a user
We are trying to find if the messaging pattern changed
So we're assuming lambda1, lamda2 and a tau at which the lambda changed
We are going to use pymc to model the lambda1, lambda2 and tau
'''
import numpy as np
import matplotlib.pyplot as plt
import pymc as pm


def figsize(width, height):
	plt.rcParams['figure.figsize'] = (width, height)


figsize(12.5, 3.5)
count_data = np.loadtxt("txtdata.csv")
n_count_data = len(count_data)


with pm.Model() as model:
	alpha = 1.0/count_data.mean()
	lambda_1 = pm.Exponential("lambda_1", alpha)
	lambda_2 = pm.Exponential("lambda_2", alpha)
	tau = pm.DiscreteUniform("tau", lower=0, upper=n_count_data-1)

with model:
	'''
	The switch in the below scheme gives lambda1 when idx is less than tau
	and lambda2 when idx is greater than tau
	'''
	idx = np.arange(n_count_data)
	lambda_ = pm.math.switch(tau > idx, lambda_1, lambda_2)

with model:
	observation = pm.Poisson("obs", lambda_, observed=count_data)

with model:
	'''
	Mysterious code to be explained later
	'''
	step = pm.Metropolis()
	trace = pm.sample(10000, tune=5000, step=step, return_inferencedata=False)


	lambda_1_samples = trace['lambda_1']
	lambda_2_samples = trace['lambda_2']
	tau_samples = trace['tau']

	figsize(12.5, 10)

	# Plot 1 => Lambda 1
	ax = plt.subplot(311)
	ax.set_autoscaley_on(False)

	plt.hist(lambda_1_samples, histtype='stepfilled', bins=30, alpha=0.85,
		label=r"posterior of $\lambda_1$", color="#A60628", density=True)
	plt.legend(loc="upper left")
	plt.title(r"""Posterior of distributions of the variables \
		$\lambda_1, \;\lambda_2,\;\tau$""")
	plt.xlim([15, 30])
	plt.xlabel(r"$\lambda_1$ value")

	# Plot 2 => Lambda 2
	ax = plt.subplot(312)
	ax.set_autoscaley_on(False)
	plt.hist(lambda_2_samples, histtype='stepfilled', bins=30, alpha=0.85,
		label=r"posterior of $\lambda_2$", color="#7A68A6", density=True)

	plt.legend(loc="upper left")
	plt.xlim([15, 30])
	plt.xlabel(r"$\lambda_2$ value")


	# Plot 3 => tau
	plt.subplot(313)
	w = 1.0/ tau_samples.shape[0] * np.ones_like(tau_samples)
	plt.hist(tau_samples, bins=n_count_data, alpha=1,
		label=r"posterior of $\tau$",
		color="#467821", weights=w, rwidth=2.)


	plt.xticks(np.arange(n_count_data))

	plt.legend(loc="upper left")
	plt.ylim([0, .75])
	plt.xlim([35, len(count_data)-20])
	plt.xlabel(r"$\tau$ (in days)")
	plt.ylabel("Probability")
	plt.show()


	# finding the mean of the ratios of both lambdas
	#print(f"Lambda 1 mean f{lambda_1_samples.mean()}")
	#print(f"Lambda 2 mean f{lambda_2_samples.mean()}")
	#ratio = 0.0
	#for a, b in zip(lambda_1_samples, lambda_2_samples):
    	#	ratio += a /b
	#ratio /= len(lambda_1_samples)
	#percentage_increase = (ratio - 1) / 100
	#print(percentage_increase);


# Finding the mean of lambda 1 when we know tau is 45
accumulator = 0.0
tau_counter = 0
for i in count_data:
	if(tau_counter == 45):
		break
	accumulator += i
	tau_counter += 1

print(accumulator/45)
