# Report
## Dataset 1
The first exercise was about detecting vehicles (cars and trucks) along a straight road. 
The proper parameters for the euclidean clustering detection pipeline were found through a trial and error process. 
The first fixed parameter was the distance threshold used by the RANSAC algorithm to fit a plane and segment the ground. 
It was increased until all the ground points were erased.
Afterward, the cluster tolerance was corrected: low values resulted in the same object being split in more than one cluster along x and z axes. 
Therefore, it was increased using the merging of two different objects as the stop condition. 
Here, one weakness of the euclidean clustering emerged: the presence of a single tolerance to build the clusters isn't sufficient (or produces less accurate clusters) if the points are distributed in different ways along the three axes. The z axis would need a higher tolerance to have stable boxes (especially with the second dataset) but this couldn't be done with a single tolerance value, since two objects (not only vehicles, also vehicles and noisy points, which is another weakness of the algorithm) would merge along the y axis. 
Initially, a voxel size configuration was found that resulted in overfitting and low frame rate while changing the euclidean clustering implementation.
Eventually, a 20 cm sided voxel was chosen and the minimum number of cluster's points was set in order to remove objects we don't care about while maintaining stable (not blinking) vehicle's boxes.
## Dataset 2
The second dataset was much harder to handle with respect to the first one: here the vehicle with the LiDAR sensor is turning and many undesired objects (flowerbeds, poles, buildings, fountains) are captured.
Furthermore, we're not dealing just with cars and trucks: we have a bycicle too (and pedestrians as well, but they are out of scope), whose shape is very different.
We need to lightly adjust the parameters used with the first dataset (especially the minimum number of points to build a cluster) and, most importantly, add a cluster filtering stage to the detection pipeline.
A number of undesired clusters can be discarded by adding checks on their size.
Looking at the distance from the ground is another possibility, especially to remove boxes associated with buildings.
Finally, more sophisticated filtering techniques could be applied. For instance, the PCA (Principal Component Analysis) dimensionality reduction method could be used in order to obtain a synthetic representation of the cluster, showing some hidden properties, such as linearity, planarity and scattering.
However, even if we apply all the heuristics mentioned above, some false positives remain. This is due to the limits of the geometric euclidean clustering's method, which can be addressed by applying deep learning approaches or performing sensor fusion with cameras.

