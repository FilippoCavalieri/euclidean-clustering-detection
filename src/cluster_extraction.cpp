#include <pcl/ModelCoefficients.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/features/normal_3d.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/sample_consensus/method_types.h>
#include <pcl/sample_consensus/model_types.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/filters/crop_box.h>
#include "../include/Renderer.hpp"
#include <pcl/point_types.h>
#include <pcl/common/common.h>
#include <pcl/common/distances.h>
#include <pcl/common/pca.h>
#include <pcl/common/centroid.h>
#include <chrono>
#include <thread>
#include <unordered_set>
#include "../include/tree_utilities.hpp"
#include <boost/filesystem.hpp>
namespace fs = boost::filesystem;
#define USE_PCL_LIBRARY
using namespace lidar_obstacle_detection;

typedef std::unordered_set<int> my_visited_set_t;

struct PCAFeatures{
    Eigen::Vector3f eigenvalues;   // λ1 ≥ λ2 ≥ λ3
    Eigen::Matrix3f eigenvectors;  // principal directions
    float linearity; // high value indicates there is a dominant direction
    float planarity; //high value indicates there are flat surfaces
    float scattering; // high value indicates the points are scattered
};

PCAFeatures computePCA(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud){
    PCAFeatures feat;

    pcl::PCA<pcl::PointXYZ> pca;
    pca.setInputCloud(cloud);

    // Eigenvalues are returned sorted descending
    feat.eigenvalues  = pca.getEigenValues();
    feat.eigenvectors = pca.getEigenVectors();

    float l1 = feat.eigenvalues[0];
    float l2 = feat.eigenvalues[1];
    float l3 = feat.eigenvalues[2];

    // Avoid division by zero
    if (l2 < 1e-6 || l3 < 1e-6)
    {
        feat.linearity  = 0.f;
        feat.planarity  = 0.f;
        feat.scattering = 0.f;
        return feat;
    }

    // Standard geometric descriptors
    feat.linearity  = (l1 - l2) / l1;
    feat.planarity  = (l2 - l3) / l1;
    feat.scattering = l3 / l1;

    return feat;
}

//This function sets up the custom kdtree using the point cloud
void setupKdtree(typename pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, my_pcl::KdTree* tree, int dimension)
{
    //insert point cloud points into tree
    for (int i = 0; i < cloud->size(); ++i)
    {
        tree->insert({cloud->at(i).x, cloud->at(i).y, cloud->at(i).z}, i);
    }
}

/*
OPTIONAL
This function computes the nearest neighbors and builds the cluster
    - Input:
        + cloud: Point cloud to be explored
        + target_ndx: i-th point to visit
        + tree: kd tree for searching neighbors
        + distanceTol: Distance tolerance to build the clusters 
        + visited: Visited points --> typedef std::unordered_set<int> my_visited_set_t;
        + cluster: Here we add points that will represent the cluster
        + max: Max cluster size
    - Output:
        + visited: already visited points
        + cluster: at the end of this function we will have one cluster
*/
void proximity(typename pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int target_index, my_pcl::KdTree* tree, float distanceTol, my_visited_set_t& visited, std::vector<int>& cluster, int max)
{
	if(cluster.size() < max){
        cluster.push_back(target_index);
        visited.insert(target_index);

        std::vector<float> point {cloud->at(target_index).x, cloud->at(target_index).y, cloud->at(target_index).z};
    
        // get all neighboring indices of point
        std::vector<int> neighborIndices = tree->search(point, distanceTol);

        for(int neighborIndex : neighborIndices){
            // if point was not visited
            if(visited.find(neighborIndex) == visited.end()){
                proximity(cloud, neighborIndex, tree, distanceTol, visited, cluster, max);
            }
            if(cluster.size() >= max){
                return;
            }
        }
    }
}

/*
OPTIONAL
This function builds the clusters following a euclidean clustering approach
    - Input:
        + cloud: Point cloud to be explored
        + tree: kd tree for searching neighbors
        + distanceTol: Distance tolerance to build the clusters 
        + setMinClusterSize: Minimum cluster size
        + setMaxClusterSize: Max cluster size
    - Output:
        + clusters: at the end of this function we will have a set of clusters
TODO: Complete the function
*/
std::vector<pcl::PointIndices> euclideanCluster(typename pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, my_pcl::KdTree* tree, float distanceTol, int setMinClusterSize, int setMaxClusterSize)
{
	my_visited_set_t visited{};    //already visited points
	std::vector<pcl::PointIndices> clusters;    //vector of PointIndices that will contain all the clusters

    for(int i = 0; i < cloud->points.size(); ++i){
        if(visited.find(i) != visited.end())
            continue;
        std::vector<int> cluster;    //vector of int that is used to store the points that the function proximity will give me back
        proximity(cloud, i, tree, distanceTol, visited, cluster, setMaxClusterSize);
        if(cluster.size() >= setMinClusterSize && cluster.size() <= setMaxClusterSize){
            pcl::PointIndices cluster_indices;
            cluster_indices.indices = cluster;
            clusters.push_back(cluster_indices);
        }
    }
	return clusters;	
}


float vehicle_to_object_distance(pcl::PointCloud<pcl::PointXYZ>::Ptr& cluster){
    pcl::PointXYZ origin (0,0,0);
    float min_distance = std::numeric_limits<float>::max();
    for(const pcl::PointXYZ& point : cluster->points){
        float distance = pcl::euclideanDistance(origin, point);
        if(distance < min_distance){
            min_distance = distance;
        }
    }
    return min_distance;
}


void ProcessAndRenderPointCloud(Renderer& renderer, pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud)
{
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_filtered(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_plane(new pcl::PointCloud<pcl::PointXYZ> ());

    std::vector<Color> colors = {Color(1,0,0), Color(1,1,0), Color(0,0,1), Color(1,0,1), Color(0,1,1)};
    renderer.RenderPointCloud(cloud, "originalCloud",colors[2]);
    
    // TODO: 1) Downsample the dataset 
    pcl::VoxelGrid<pcl::PointXYZ> vg;
    vg.setInputCloud(cloud);
    vg.setLeafSize(0.2f, 0.2f, 0.2f);	
    vg.filter(*cloud_filtered);
    std::cout << "DOWNSAMPLING: " << cloud_filtered->points.size() << " data points after downsampling " << std::endl;

    // 2) here we crop the points that are far away from us, in which we are not interested
    pcl::CropBox<pcl::PointXYZ> cb(true);
    cb.setInputCloud(cloud_filtered);
    cb.setMin(Eigen::Vector4f(-20, -6, -2, 1));
    cb.setMax(Eigen::Vector4f( 30, 7, 5, 1));
    cb.filter(*cloud_filtered);
    std::cout << "CROPPING: " << cloud_filtered->points.size() << " data points after cropping " << std::endl;

    //renderer.RenderPointCloud(cloud_filtered, "croppedCloud",colors[4]);

    
    // TODO: 3) Segmentation and apply RANSAC
    pcl::SACSegmentation<pcl::PointXYZ> seg;
    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
    pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setMaxIterations(100);
    seg.setDistanceThreshold(0.2);


    // TODO: 4) iterate over the filtered cloud, segment and remove the planar inliers 
    int nr_points = (int)cloud_filtered->size();
    while(cloud_filtered->size() > 0.3 * nr_points)
    {
        // Segment the largest planar component from the remaining cloud
        seg.setInputCloud(cloud_filtered);
        seg.segment(*inliers, *coefficients);
        if (inliers->indices.size() == 0)
        {
            std::cout << "Could not estimate a planar model for the given dataset." << std::endl;
            break;
        }

        // Extract the planar inliers from the input cloud
        pcl::ExtractIndices<pcl::PointXYZ> extract;
        extract.setInputCloud(cloud_filtered);
        extract.setIndices(inliers);
        extract.setNegative(false);

        // Get the points associated with the planar surface
        extract.filter(*cloud_plane);
        // std::cout << "PointCloud representing the planar component: " << cloud_plane->size () << " data points." << std::endl;

        // Remove the planar inliers, extract the rest
        extract.setNegative(true);
        extract.filter(*cloud_filtered);
    }
    std::cout << "GROUND SEGMENTATION: " << cloud_filtered->points.size() << " data points after removing ground planes " << std::endl;
    
    //renderer.RenderPointCloud(cloud_filtered, "segmentedCloud",colors[1]);
    
    // TODO: 5) Create the KDTree and the vector of PointIndices
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>);
    tree->setInputCloud(cloud_filtered); 
    std::vector<pcl::PointIndices> cluster_indices;

    // TODO: 6) Set the spatial tolerance for new cluster candidates (pay attention to the tolerance!!!)
    pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
    ec.setClusterTolerance(0.40); // 40cm
    ec.setMinClusterSize(80);
    ec.setMaxClusterSize(25000);
    ec.setSearchMethod(tree);
    ec.setInputCloud(cloud_filtered);
    
    #ifdef USE_PCL_LIBRARY
        //PCL functions
        ec.extract(cluster_indices);
    #else
        // Optional assignment
        my_pcl::KdTree treeM;
        treeM.set_dimension(3);
        setupKdtree(cloud_filtered, &treeM, 3);
        float clusterTolerance = 0.4;
        int setMinClusterSize = 80;
        int setMaxClusterSize = 25000;
        cluster_indices = euclideanCluster(cloud_filtered, &treeM, clusterTolerance, setMinClusterSize, setMaxClusterSize);
    #endif

    std::cout << "CLUSTERING: " << cluster_indices.size() << " clusters have been found" << std::endl;

    // Now we extracted the clusters out of our point cloud and saved the indices in cluster_indices. 
    // To separate each cluster out of the vector<PointIndices> we have to iterate through cluster_indices, create a new PointCloud for each entry and write all points of the current cluster in the PointCloud.
    // Compute euclidean distance
    int j = 0;
    int clusterId = 0;
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> clusters;
    for (std::vector<pcl::PointIndices>::const_iterator it = cluster_indices.begin(); it != cluster_indices.end(); ++it)
    {
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_cluster(new pcl::PointCloud<pcl::PointXYZ>);
        for (std::vector<int>::const_iterator pit = it->indices.begin(); pit != it->indices.end(); ++pit){
            cloud_cluster->push_back((*cloud_filtered)[*pit]); 
        }
        cloud_cluster->width = cloud_cluster->size();
        cloud_cluster->height = 1;
        cloud_cluster->is_dense = true;
        clusters.push_back(cloud_cluster);

        pcl::PointXYZ minPt, maxPt;
        pcl::getMinMax3D(*cloud_cluster, minPt, maxPt);

        /*
        // Removing false positives (flowerbeds, poles, buildings, fountain)
        //Size filtering
        float length = maxPt.x - minPt.x;
        float width  = maxPt.y - minPt.y;
        float height = maxPt.z - minPt.z;
        
        if((length < 1.0 || length > 5.0) || (width < 0.3 || width > 3.0) || (height < 0.5 || height > 2.2)){
            continue;
        }

        //Vehicles touch the ground, so we can filter out clusters that are too high above the ground
        if(minPt.z > 0.4){
            continue;
        }

        //Principal Component Analysis filtering
        PCAFeatures pca_features = computePCA(cloud_cluster);
        if(pca_features.linearity < 0.3){
            continue;
        }
        if(pca_features.scattering > 0.2){
            continue;
        }
        */

        // TODO: 7) render the cluster without rendering the original cloud 
        renderer.RenderPointCloud(cloud_cluster, "cluster"+std::to_string(clusterId),colors[3]);

        //Here we create the bounding box on the detected clusters
        Box box{minPt.x, minPt.y, minPt.z, maxPt.x, maxPt.y, maxPt.z};
        //TODO: 8) Here you can plot the distance of each cluster w.r.t ego vehicle
        float distance = vehicle_to_object_distance(cloud_cluster);
        renderer.addText(minPt.x, minPt.y, minPt.z, "distance"+std::to_string(clusterId), std::to_string(distance) + " m");
        //TODO: 9) Here you can color the vehicles that are both in front and 5 meters away from the ego vehicle
        //please take a look at the function RenderBox to see how to color the box
        Color boxColor = (distance < 5.0 || minPt.x > 0) ? Color(1,0,0) : Color(0,1,0);
        renderer.RenderBox(box, j, boxColor);

        clusterId++;
        j++;
    }
}


int main(int argc, char* argv[])
{
    Renderer renderer;
    renderer.InitCamera(CameraAngle::XY);
    // Clear viewer
    renderer.ClearViewer();

    pcl::PointCloud<pcl::PointXYZ>::Ptr input_cloud (new pcl::PointCloud<pcl::PointXYZ>);

    std::vector<boost::filesystem::path> stream(boost::filesystem::directory_iterator{"/home/filippo/Ingegneria/ads_lab/assignment_1/dataset_1/"},
                                                boost::filesystem::directory_iterator{});

    // sort files in ascending (chronological) order
    std::sort(stream.begin(), stream.end());

    auto streamIterator = stream.begin();

    while(not renderer.WasViewerStopped())
    {
        renderer.ClearViewer();

        pcl::PCDReader reader;
        reader.read(streamIterator->string(), *input_cloud);
        std::cout << "Loaded " << input_cloud->points.size() << " data points from " << streamIterator->string() << std::endl;
        auto startTime = std::chrono::steady_clock::now();
        ProcessAndRenderPointCloud(renderer, input_cloud);
        auto endTime = std::chrono::steady_clock::now();
        auto elapsedTime = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime);
        std::cout << "Object detection took " << elapsedTime.count() << " milliseconds" << std::endl;
        
        //std::this_thread::sleep_for(std::chrono::milliseconds(300)); // for visual debugging
        if(not Renderer::isPaused()){
            streamIterator++;
            if(streamIterator == stream.end())
                streamIterator = stream.begin();
        }

        renderer.SpinViewerOnce();
    }
}
