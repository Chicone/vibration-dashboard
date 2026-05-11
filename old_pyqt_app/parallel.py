#!/usr/bin/python
# -*- coding: UTF-8 -*-
# import pyopencl as cl
# from pyopencl import array
# import numpy as np
# import time
# import random

# example provided by Roger Pau Monn'e

from __future__ import print_function
from __future__ import absolute_import
import pyopencl as cl
import numpy
import numpy.linalg as la
import datetime
from time import time
data_points = 2 ** 26  # ~8 million data points, ~32 MB data
workers = 2 ** 6  # 256 workers, play with this to see performance differences
# eg: 2**0 => 1 worker will be non-parallel execution on gpu
# data points must be a multiple of workers

a = numpy.random.rand(data_points).astype(numpy.float32)
b = numpy.random.rand(data_points).astype(numpy.float32)
c_result = numpy.empty_like(a)

# Speed in normal CPU usage
time1 = time()
c_temp = (a + b)  # adds each element in a to its corresponding element in b
c_temp = c_temp * c_temp  # element-wise multiplication
c_result = c_temp * (a / 2.0)  # element-wise half a and multiply
time2 = time()

print("Execution time of test without OpenCL: ", time2 - time1, "s")

for platform in cl.get_platforms():
    for device in platform.get_devices():
        print("===============================================================")
        print("Platform name:", platform.name)
        print("Platform profile:", platform.profile)
        print("Platform vendor:", platform.vendor)
        print("Platform version:", platform.version)
        print("---------------------------------------------------------------")
        print("Device name:", device.name)
        print("Device type:", cl.device_type.to_string(device.type))
        print("Device memory: ", device.global_mem_size // 1024 // 1024, 'MB')
        print("Device max clock speed:", device.max_clock_frequency, 'MHz')
        print("Device compute units:", device.max_compute_units)
        print("Device max work group size:", device.max_work_group_size)
        print("Device max work item sizes:", device.max_work_item_sizes)

        # Simnple speed test
        ctx = cl.Context([device])
        queue = cl.CommandQueue(ctx,
                                properties=cl.command_queue_properties.PROFILING_ENABLE)

        mf = cl.mem_flags
        a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
        b_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=b)
        dest_buf = cl.Buffer(ctx, mf.WRITE_ONLY, b.nbytes)

        prg = cl.Program(ctx, """
            __kernel void sum(__global const float *a,
            __global const float *b, __global float *c)
            {
                        int gid = get_global_id(0);
                        float a_temp;
                        float b_temp;
                        float c_temp;
                        a_temp = a[gid]; // my a element (by global ref)
                        b_temp = b[gid]; // my b element (by global ref)

                        c_temp = a_temp+b_temp; // sum of my elements
                        c_temp = c_temp * c_temp; // product of sums
                        c_temp = c_temp * (a_temp/2.0f); // times 1/2 my a
                        c[gid] = c_temp; // store result in global memory
                }
                """).build()

        global_size = (data_points,)
        local_size = (workers,)
        preferred_multiple = cl.Kernel(prg, 'sum').get_work_group_info( \
            cl.kernel_work_group_info.PREFERRED_WORK_GROUP_SIZE_MULTIPLE, \
            device)

        print("Data points:", data_points)
        print("Workers:", workers)
        print("Preferred work group size multiple:", preferred_multiple)

        if (workers % preferred_multiple):
            print("Number of workers not a preferred multiple (%d*N)." \
                  % (preferred_multiple))
            print("Performance may be reduced.")

        exec_evt = prg.sum(queue, global_size, local_size, a_buf, b_buf, dest_buf)
        exec_evt.wait()
        elapsed = 1e-9 * (exec_evt.profile.end - exec_evt.profile.start)

        print("Execution time of test: %g s" % elapsed)

        c = numpy.empty_like(a)
        cl.enqueue_read_buffer(queue, dest_buf, c).wait()
        equal = numpy.all(c == c_result)

        if not equal:
            print("Results doesn't match!!")
        else:
            print("Results OK")




# if __name__ == "__main__":
#
#     platform = cl.get_platforms()[0]
#     device = platform.get_devices()[1]
#     cntxt = cl.Context([device])
#
#     # this line would create a context
# #    cntxt = cl.create_some_context()
#
#     # now create a command queue in the context
#     queue = cl.CommandQueue(cntxt)
#
#     n = 536870912
#
#     # create some data array to give as input to Kernel and get output
#     # num1 = np.array(range(n), dtype=np.int32)
#     # num2 = np.array(range(n), dtype=np.int32)
#     num1 = np.array(np.random.randint(0, 127, n), dtype=np.int32)
#     num2 = np.array(np.random.randint(0, 127, n), dtype=np.int32)
#
#     out = np.empty(num1.shape, dtype=np.int32)
#
#     start = time.time()
#
#
#     kk = num1*num1 + num2*num2
#
#     #print "Output :", kk[len(kk)-1]
#
#     end = time.time()
#     time1 = (end - start)
#     print time1
#
#     start = time.time()
#
#     # create the buffers to hold the values of the input
#     num1_buf = cl.Buffer(cntxt, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=num1)
#     num2_buf = cl.Buffer(cntxt, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=num2)
#
#     # create output buffer
#     out_buf = cl.Buffer(cntxt, cl.mem_flags.WRITE_ONLY, out.nbytes)
#
#     # Kernel Program
#     code = """
#     __kernel void frst_prog(__global int* num1, __global int* num2,__global int* out)
#     {
#         int i = get_global_id(0);
#         out[i] = num1[i]*num1[i]+ num2[i]*num2[i];
#     }
#     """
#
#     # build the Kernel
#     bld = cl.Program(cntxt, code).build()
#
#     # Kernel is now launched
#     launch = bld.frst_prog(queue, num1.shape, None, num1_buf, num2_buf, out_buf)
#
#     # wait till the process completes
#     launch.wait()
#
#     cl.enqueue_read_buffer(queue, out_buf, out).wait()
#
#     end = time.time()
#     time2 = (end - start)
#     print time2
#
#     # print the output
#     #print "Number1:", num1
#     #print "Number2:", num2
#     #print "Output :", out[len(out)-1]
#     print time1/time2


# if __name__ == "__main__":
#     n = 10000000
#     vector = numpy.zeros((1, 1), cl.array.vec.float4)
#     matrix = numpy.zeros((1, n), cl.array.vec.float4)
#     for i in range(n):
#
#         matrix[0,i] = tuple(numpy.random.randint(1,10,4))
#     # matrix[0, 0] = (1, 2, 4, 8)
#     # matrix[0, 1] = (16, 32, 64, 128)
#     # matrix[0, 2] = (3, 6, 9, 12)
#     # matrix[0, 3] = (5, 10, 15, 25)
#     vector[0, 0] = (1, 2, 4, 8)
#     print matrix
#
#     start = time.time()
#
#     ## Step #1. Obtain an OpenCL platform.
#     platform = cl.get_platforms()[0]
#
#     ## It would be necessary to add some code to check the check the support for
#     ## the necessary platform extensions with platform.extensions
#
#     ## Step #2. Obtain a device id for at least one device (accelerator).
#     device = platform.get_devices()[0]
#
#     ## It would be necessary to add some code to check the check the support for
#     ## the necessary device extensions with device.extensions
#
#     ## Step #3. Create a context for the selected device.
#     context = cl.Context([device])
#
#     ## Step #4. Create the accelerator program from source code.
#     ## Step #5. Build the program.
#     ## Step #6. Create one or more kernels from the program functions.
#     program = cl.Program(context, """
#         __kernel void matrix_dot_vector(__global const float4 *matrix,
#         __global const float4 *vector, __global float *result)
#         {
#           int gid = get_global_id(0);
#           result[gid] = dot(matrix[gid], vector[0]);
#         }
#         """).build()
#
#     ## Step #7. Create a command queue for the target device.
#     queue = cl.CommandQueue(context)
#
#     ## Step #8. Allocate device memory and move input data from the host to the device memory.
#     mem_flags = cl.mem_flags
#     matrix_buf = cl.Buffer(context, mem_flags.READ_ONLY | mem_flags.COPY_HOST_PTR, hostbuf=matrix)
#     vector_buf = cl.Buffer(context, mem_flags.READ_ONLY | mem_flags.COPY_HOST_PTR, hostbuf=vector)
#     matrix_dot_vector = numpy.zeros(n, numpy.float32)
#     destination_buf = cl.Buffer(context, mem_flags.WRITE_ONLY, matrix_dot_vector.nbytes)
#
#     ## Step #9. Associate the arguments to the kernel with kernel object.
#     ## Step #10. Deploy the kernel for device execution.
#     program.matrix_dot_vector(queue, matrix_dot_vector.shape, None, matrix_buf, vector_buf, destination_buf)
#
#     ## Step #11. Move the kernel’s output data to host memory.
#     cl.enqueue_copy(queue, matrix_dot_vector, destination_buf)
#
#     ## Step #12. Release context, program, kernels and memory.
#     ## PyOpenCL performs this step for you, and therefore,
#     ## you don't need to worry about cleanup code
#
#     print(matrix_dot_vector)
#     print matrix_dot_vector.shape
#
#     end = time.time()
#     print(end - start)




    # import pyopencl as cl
# platforms = cl.get_platforms ()
# my_platform = platforms[0]
# print my_platform.vendor
#
# devices = my_platform.get_devices ()
# my_device = devices [1]
# print my_device.name
#
# ctx = cl.Context([my_device])
# cpq = cl.command_queue_properties
# queue = cl.CommandQueue(ctx, my_device, cpq.PROFILING_ENABLE)
#
# ctx2 = cl.create_some_context()
# queue2 = cl.CommandQueue(ctx)
#
# print cl.get_platforms()
# platform_extensions = platforms[0].extensions
# print platform_extensions
# supports_cl_APPLE_query_kernel_names = platform_extensions.__contains__('cl_APPLE_query_kernel_names')
# print supports_cl_APPLE_query_kernel_names
# print my_device.address_bits
# print my_device.extensions
# print my_device.global_mem_size
# print my_device.max_work_group_size
# print my_device.name
# print my_device.vendor
# gpu_devices = platforms[0].get_devices(cl.device_type.GPU)
# gpu_device_extensions = gpu_devices[0].extensions
# print gpu_device_extensions