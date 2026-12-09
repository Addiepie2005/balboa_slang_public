import final_project_common;

bool intersect_sphere(float3 origin, Sphere sphere, float3 dir, out float2 t){
    float3 center_to_origin = origin - sphere.center;
    float a = dot(dir, dir);
    float b = 2 * dot(center_to_origin, dir);
    float c = dot(center_to_origin, center_to_origin) - (sphere.radius * sphere.radius);

    return solve_quadratic(a, b, c, t);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid : SV_DispatchThreadID,
                  uniform float3 background,
                  uniform Camera camera,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<TriangleMesh> meshes,
                  StructuredBuffer<float3> vertices,
                  StructuredBuffer<float3> vertex_normals,
                  StructuredBuffer<uint3> triangles,
                  StructuredBuffer<BVHNode> bvh_nodes,
                  StructuredBuffer<PointLight> lights,
                  uniform int num_lights,
                  uniform int max_depth,
                  RWTexture2D<float4> image) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    // find the width and height of the image plane
    float a_ratio = float(width) / float(height);
    float F = radians(camera.fov_x);
    float image_width = 2 * tan(F / 2.0);
    float image_height = image_width / a_ratio;

    float line_radius = 1.5;   // Width of the circle of rays we are going to shoot
    int center_id = -1;
    float center_depth = 1e30;
    int darkness_points = 0;
    float inv_depth[9];

    // sample 0 is this pixel, samples 1-8 form a circle around it
    for (int s = 0; s < 9; s++) {
        float2 offset = float2(0.0);
        if (s > 0) { //Rotate and encircle the main pixel (pixel 0)
            float angle = radians(45.0 * s);
            offset = line_radius * float2(cos(angle), sin(angle));
        }

        float px = (2.0 * (tid.x + 0.5 + offset.x) / width - 1.0) * image_width / 2;
        float py = (1.0 - 2.0 * (tid.y + 0.5 + offset.y) / height) * image_height / 2;

        float3 origin = float3(0.0);
        float3 dir = float3(px, py, -1.0);

        origin = xform_pt(camera.cam_to_world, origin);
        dir = xform_vec(camera.cam_to_world, dir);

        float closest_depth = 1e30;
        int closest_id = -1;

        for (int i = 0; i < num_shapes; i++){
            Shape shape = shapes[i];

            float3 obj_origin = xform_pt(shape.world_to_obj, origin);
            float3 obj_dir = xform_vec(shape.world_to_obj, dir);

            switch(shape.type){
                case ShapeType.Sphere:

                    Sphere sphere = spheres[shape.index];

                    float2 t;
                    if (!intersect_sphere(obj_origin, sphere, obj_dir, t)) {
                        continue;
                    }

                    float t0 = min(t.x, t.y);
                    float t1 = max(t.x, t.y);
                    float closest_intersect;
                    if(t0 > EPSILON){
                        closest_intersect = t0;
                    } else {
                        closest_intersect = t1;
                    }
                    if (closest_intersect <= EPSILON) {
                        continue;
                    }

                    if(closest_intersect < closest_depth){
                        closest_depth = closest_intersect;
                        closest_id = i;
                    }

                    break;

                case ShapeType.TriangleMesh:

                    TriangleMesh mesh = meshes[shape.index];
                    int root = mesh.bvh_root_index;
                    int end = bvh_nodes[root].next_index;

                    int index = root;
                    while(index >= 0 && index < end){
                        BVHNode node = bvh_nodes[index];

                        if(!intersect_aabb(node.bbox_min, node.bbox_max, obj_origin, obj_dir, EPSILON, closest_depth)){
                            index = node.next_index;
                            continue;
                        }

                        if(node.is_leaf){
                            for (uint j = node.triangle_begin; j < node.triangle_end; j++){
                                uint3 tri = triangles[j] + mesh.vertex_offset;
                                float3 p0 = vertices[tri.x];
                                float3 p1 = vertices[tri.y];
                                float3 p2 = vertices[tri.z];

                                float t;
                                float3 barycentrics;
                                if (intersect_tri(p0, p1, p2, obj_origin, obj_dir, EPSILON, closest_depth, barycentrics, t)){
                                    closest_depth = t;
                                    closest_id = i;
                                }
                            }
                            index = node.next_index;
                        } else {
                            index = index + 1;
                        }
                    }

                    break;
            }
        }

        inv_depth[s] = 1.0 / closest_depth;

        if (s == 0) {
            center_id = closest_id;
        } else if (closest_id != center_id) {
            darkness_points++;   // rays 1-8 maybe hit a different object from ray 0 meaning
                                 // it is probably near a boundary and may need to be colored
        }
    }
    
    // samples s and s + 4 are on opposite sides of the pixel
    for (int s = 1; s <= 4; s++) {
        float bend = abs(inv_depth[s] + inv_depth[s + 4] - 2.0 * inv_depth[0]);
        if (bend > 0.01 * inv_depth[0]) {
            darkness_points++;
        }
    }

    // lower darkness_points counts become gray, which smooths the line
    float darkness = saturate(darkness_points / 4.0);
    float3 color = float3(1.0 - darkness);

    image[tid] = float4(color, 1.0);
}