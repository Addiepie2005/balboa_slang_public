import slangpy as spy
import device
import buffer
import window
import math
import time
import statistics
import numpy as np
import image
from PIL import Image
import os
from . import final_project_scene
import json

def save_output(args, slang_device, img, bindings, render, update, duration):
    # renders the scene at time t and returns the image as a numpy array
    def render_frame(t):
        update(t, bindings)
        command_encoder = slang_device.create_command_encoder()
        render(command_encoder, bindings, img)
        submit_id = slang_device.submit_command_buffer(
            command_encoder.finish()
        )
        # explicit synchronization
        slang_device.wait_for_submit(submit_id)
        return img.to_numpy()

    if args.output.lower().endswith('.mp4'):
        import imageio.v2 as imageio
        fps = getattr(args, 'fps', 30)
        num_frames = max(1, int(round(duration * fps)))
        with imageio.get_writer(args.output, fps=fps, codec='libx264', quality=8) as writer:
            for frame_index in range(num_frames):
                t = frame_index / fps
                frame = render_frame(t)
                # float RGBA -> 8-bit RGB for the video
                                # linear -> sRGB (gamma correction), then to 8-bit
                rgb = np.clip(frame[:, :, :3], 0.0, 1.0) ** (1.0 / 2.2)
                rgb8 = (rgb * 255).astype(np.uint8)
                writer.append_data(rgb8)
                print(f'frame {frame_index + 1}/{num_frames}', end='\r')
        print()
    else:
        t = args.time % duration if \
            hasattr(args, 'time') and duration > 0 else 0.0
        image.save_png(args.output, render_frame(t))

def cel_shading(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'final_project/cel_shading.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = final_project_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = final_project_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            final_project_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        save_output(args, slang_device, img, bindings, render, update, duration)


def dot_shading(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'final_project/dot_shading.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = final_project_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = final_project_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            final_project_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        save_output(args, slang_device, img, bindings, render, update, duration)

def color_dots_shading(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'final_project/color_dots_shading.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = final_project_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)

    def update_scene(t,
                    bindings,
                    scene,
                    shapes,
                    module,
                    slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = final_project_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            final_project_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                        compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        save_output(args, slang_device, img, bindings, render, update, duration)

def contour_shading(args):
    slang_device = spy.create_device()
    compute_shader = device.load_compute_shader(slang_device, 'final_project/contour_shading.slang')
    img = buffer.create_texture_2d(slang_device, args.width, args.height)

    bindings, scene, shapes = final_project_scene.upload_scene(
        args.scene, compute_shader.module, slang_device, use_bvh=True)

    def update_scene(t,
                     bindings,
                     scene,
                     shapes,
                     module,
                     slang_device):
        # Update the bindings & shapes in-place
        # the caller is responsible for passing the arrays/dictionaries

        # Interpolate the animation
        for i, obj in enumerate(scene['objects']):
            M = final_project_scene.get_transformation(obj, t)
            shapes[i]['obj_to_world'] = M
            shapes[i]['world_to_obj'] = np.linalg.inv(M)
        # Update the GPU buffer for shapes
        bindings['shapes'] = buffer.create_structured_buffer(
            slang_device, module.Shape, shapes)
        # Interpolate the animation for camera
        camera = scene.get('camera', {})
        bindings['camera']['cam_to_world'] = \
            final_project_scene.get_transformation(camera, t)

    duration = scene.get('duration', 0.0)

    def update(t, bindings):
        if duration > 0:
            t = t % duration
            update_scene(t, bindings, scene, shapes,
                         compute_shader.module, slang_device)
        return bindings

    def render(command_encoder, bindings, img):
        compute_shader.kernel.dispatch(
            thread_count=[args.width, args.height, 1],
            command_encoder=command_encoder,
            image=img,
            **bindings,
        )

    if args.output == None:
        app = window.App(slang_device, img)
        app.run(bindings, render, update)
    else:
        save_output(args, slang_device, img, bindings, render, update, duration)

    

