//! Vulkan compute unique-first mapper (Adreno / Mali / NVIDIA).

use crate::index::CompactIndex;
use ash::vk;
use ash::{Device, Entry, Instance};
use std::ffi::CStr;
use std::mem::size_of;

const WGSL: &str = include_str!("../vulkan/map.wgsl");

struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
}

pub struct VulkanMapper {
    _entry: Entry,
    instance: Instance,
    device: Device,
    queue: vk::Queue,
    qfam: u32,
    pool: vk::CommandPool,
    desc_pool: vk::DescriptorPool,
    desc_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    shader: vk::ShaderModule,
    genome: Buf,
    keys: Buf,
    pos: Buf,
    coff: Buf,
    clen: Buf,
    reads: Buf,
    out: Buf,
    ubo: Buf,
    desc: vk::DescriptorSet,
    read_cap: usize,
    nchrom: u32,
    nkeys: u32,
    g: u32,
    k: i32,
    s: i32,
}

fn vk_err(e: vk::Result) -> String {
    format!("vulkan: {e:?}")
}

fn compile_spirv() -> Result<Vec<u32>, String> {
    let module = naga::front::wgsl::parse_str(WGSL).map_err(|e| format!("wgsl: {e}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    let info = validator.validate(&module).map_err(|e| format!("naga validate: {e}"))?;
    let opts = naga::back::spv::Options {
        lang_version: (1, 3),
        flags: naga::back::spv::WriterFlags::empty(),
        ..Default::default()
    };
    naga::back::spv::write_vec(&module, &info, &opts, None).map_err(|e| format!("spirv: {e}"))
}

fn find_host_mem(instance: &Instance, pdev: vk::PhysicalDevice, bits: u32) -> Result<u32, String> {
    let props = unsafe { instance.get_physical_device_memory_properties(pdev) };
    for i in 0..props.memory_type_count {
        if bits & (1 << i) != 0 {
            let flags = props.memory_types[i as usize].property_flags;
            if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                return Ok(i);
            }
        }
    }
    Err("no HOST_VISIBLE|HOST_COHERENT memory type".into())
}

fn pack_u8(bytes: &[u8]) -> Vec<u32> {
    let n = (bytes.len() + 3) / 4;
    let mut out = vec![0u32; n];
    for (i, b) in bytes.iter().enumerate() {
        out[i / 4] |= (*b as u32) << ((i % 4) * 8);
    }
    out
}

impl VulkanMapper {
    pub fn available() -> bool {
        match Self::probe() {
            Ok(()) => true,
            Err(e) => {
                eprintln!("japality-aligner vulkan probe: {e}");
                false
            }
        }
    }

    fn probe() -> Result<(), String> {
        let entry = unsafe { Entry::load().map_err(|e| e.to_string())? };
        let app = vk::ApplicationInfo {
            api_version: vk::make_api_version(0, 1, 1, 0),
            ..Default::default()
        };
        let info = vk::InstanceCreateInfo {
            p_application_info: &app,
            ..Default::default()
        };
        let instance = unsafe { entry.create_instance(&info, None).map_err(vk_err)? };
        let n = unsafe { instance.enumerate_physical_devices().map_err(vk_err)? }.len();
        unsafe { instance.destroy_instance(None) };
        if n == 0 {
            Err("no vulkan devices".into())
        } else {
            Ok(())
        }
    }

    pub fn new(index: &CompactIndex) -> Result<Self, String> {
        let entry = unsafe { Entry::load().map_err(|e| e.to_string())? };
        let app = vk::ApplicationInfo {
            api_version: vk::make_api_version(0, 1, 1, 0),
            p_application_name: c"japality-aligner".as_ptr(),
            ..Default::default()
        };
        let info = vk::InstanceCreateInfo {
            p_application_info: &app,
            ..Default::default()
        };
        let instance = unsafe { entry.create_instance(&info, None).map_err(vk_err)? };
        let pdevs = unsafe { instance.enumerate_physical_devices().map_err(vk_err)? };
        let mut chosen = None;
        for pdev in pdevs {
            let qf = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
            if let Some((fam, _)) = qf.iter().enumerate().find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                chosen = Some((pdev, fam as u32));
                break;
            }
        }
        let (pdev, qfam) = chosen.ok_or("no compute queue")?;
        let prio = [1.0f32];
        let qinfo = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&prio);
        let qinfos = [qinfo];
        let dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfos);
        let device = unsafe { instance.create_device(pdev, &dinfo, None).map_err(vk_err)? };
        let queue = unsafe { device.get_device_queue(qfam, 0) };
        let pool = unsafe {
            device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(qfam)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(vk_err)?
        };

        let spirv = compile_spirv()?;
        let shader = unsafe {
            device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv), None)
                .map_err(vk_err)?
        };

        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..8u32)
            .map(|i| {
                let ty = if i == 7 {
                    vk::DescriptorType::UNIFORM_BUFFER
                } else if i == 6 {
                    vk::DescriptorType::STORAGE_BUFFER
                } else {
                    vk::DescriptorType::STORAGE_BUFFER
                };
                vk::DescriptorSetLayoutBinding {
                    binding: i,
                    descriptor_type: ty,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    ..Default::default()
                }
            })
            .collect();
        let desc_layout = unsafe {
            device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(vk_err)?
        };
        let layouts = [desc_layout];
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None)
                .map_err(vk_err)?
        };
        let name = CStr::from_bytes_with_nul(b"main\0").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(name);
        let cis = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        let pipes = unsafe {
            device
                .create_compute_pipelines(vk::PipelineCache::null(), &cis, None)
                .map_err(|(_, e)| vk_err(e))?
        };
        let pipeline = pipes[0];

        let desc_pool = unsafe {
            device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&[
                            vk::DescriptorPoolSize {
                                ty: vk::DescriptorType::STORAGE_BUFFER,
                                descriptor_count: 7,
                            },
                            vk::DescriptorPoolSize {
                                ty: vk::DescriptorType::UNIFORM_BUFFER,
                                descriptor_count: 1,
                            },
                        ]),
                    None,
                )
                .map_err(vk_err)?
        };
        let desc = unsafe {
            device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(desc_pool)
                        .set_layouts(&layouts),
                )
                .map_err(vk_err)?[0]
        };

        let mut mk = |dev: &Device, inst: &Instance, bytes: usize| -> Result<Buf, String> {
            let info = vk::BufferCreateInfo::default()
                .size(bytes as u64)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { dev.create_buffer(&info, None).map_err(vk_err)? };
            let req = unsafe { dev.get_buffer_memory_requirements(buffer) };
            let mem_i = find_host_mem(inst, pdev, req.memory_type_bits)?;
            let memory = unsafe {
                dev.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mem_i),
                    None,
                )
                .map_err(vk_err)?
            };
            unsafe { dev.bind_buffer_memory(buffer, memory, 0).map_err(vk_err)? };
            Ok(Buf {
                buffer,
                memory,
                size: req.size,
            })
        };

        let gpack = pack_u8(&index.genome.seq);
        let genome = mk(&device, &instance, gpack.len() * 4)?;
        write_buf(&device, &genome, bytemuck_u32(&gpack))?;
        let keys = mk(&device, &instance, index.unique_keys.len().max(1) * 4)?;
        write_buf(&device, &keys, bytemuck_u32(&index.unique_keys))?;
        let pos = mk(&device, &instance, index.unique_pos.len().max(1) * 4)?;
        write_buf(&device, &pos, bytemuck_i32(&index.unique_pos))?;
        let coff_v: Vec<i32> = index.genome.offsets.iter().map(|&x| x as i32).collect();
        let clen_v: Vec<i32> = index.genome.chrom_len.iter().map(|&x| x as i32).collect();
        let coff = mk(&device, &instance, coff_v.len().max(1) * 4)?;
        write_buf(&device, &coff, bytemuck_i32(&coff_v))?;
        let clen = mk(&device, &instance, clen_v.len().max(1) * 4)?;
        write_buf(&device, &clen, bytemuck_i32(&clen_v))?;

        let read_cap = 4096usize * 160;
        let reads = mk(&device, &instance, ((read_cap + 3) / 4) * 4)?;
        let out = mk(&device, &instance, 4096 * 16)?;
        let ubo = mk(&device, &instance, 32)?;

        let this = Self {
            _entry: entry,
            instance,
            device,
            queue,
            qfam,
            pool,
            desc_pool,
            desc_layout,
            pipeline_layout,
            pipeline,
            shader,
            genome,
            keys,
            pos,
            coff,
            clen,
            reads,
            out,
            ubo,
            desc,
            read_cap,
            nchrom: coff_v.len() as u32,
            nkeys: index.unique_keys.len() as u32,
            g: index.genome.seq.len() as u32,
            k: index.k as i32,
            s: index.s as i32,
        };
        this.write_desc();
        Ok(this)
    }

    fn write_desc(&self) {
        let infos = [
            vk::DescriptorBufferInfo {
                buffer: self.genome.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: self.keys.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: self.pos.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: self.coff.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: self.clen.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: self.reads.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: self.out.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            vk::DescriptorBufferInfo {
                buffer: self.ubo.buffer,
                offset: 0,
                range: 32,
            },
        ];
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| vk::WriteDescriptorSet {
                dst_set: self.desc,
                dst_binding: i as u32,
                descriptor_count: 1,
                descriptor_type: if i == 7 {
                    vk::DescriptorType::UNIFORM_BUFFER
                } else {
                    vk::DescriptorType::STORAGE_BUFFER
                },
                p_buffer_info: info,
                ..Default::default()
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    pub fn map_batch(
        &mut self,
        reads: &[u8],
        batch: usize,
        stride: usize,
        max_ham: i32,
        _do_multi: bool,
        _do_mm: bool,
        start: &mut [i32],
        ham: &mut [i32],
        nv: &mut [i32],
        strand: &mut [i32],
    ) -> Result<(), String> {
        let need_r = batch * stride;
        if need_r > self.read_cap || batch * 16 > self.out.size as usize {
            return Err("vulkan batch too large for allocated buffers".into());
        }
        let packed = pack_u8(reads);
        write_buf(&self.device, &self.reads, bytemuck_u32(&packed))?;
        #[repr(C)]
        struct Params {
            g: u32,
            nkeys: u32,
            nchrom: u32,
            batch: u32,
            stride: u32,
            k: u32,
            s: u32,
            max_ham: i32,
        }
        let p = Params {
            g: self.g,
            nkeys: self.nkeys,
            nchrom: self.nchrom,
            batch: batch as u32,
            stride: stride as u32,
            k: self.k as u32,
            s: self.s as u32,
            max_ham,
        };
        write_buf(&self.device, &self.ubo, unsafe {
            std::slice::from_raw_parts(&p as *const Params as *const u8, size_of::<Params>())
        })?;

        let alloc = [vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1)];
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc[0]).map_err(vk_err)?[0] };
        unsafe {
            self.device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(vk_err)?;
            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[self.desc],
                &[],
            );
            let groups = (batch as u32 + 63) / 64;
            self.device.cmd_dispatch(cmd, groups, 1, 1);
            self.device.end_command_buffer(cmd).map_err(vk_err)?;
            let bufs = [cmd];
            let submit = vk::SubmitInfo::default().command_buffers(&bufs);
            self.device.queue_submit(self.queue, &[submit], vk::Fence::null()).map_err(vk_err)?;
            self.device.queue_wait_idle(self.queue).map_err(vk_err)?;
            self.device.free_command_buffers(self.pool, &[cmd]);
        }

        let raw = read_buf(&self.device, &self.out, batch * 16)?;
        for i in 0..batch {
            let o = i * 16;
            start[i] = i32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
            ham[i] = i32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
            nv[i] = i32::from_le_bytes(raw[o + 8..o + 12].try_into().unwrap());
            strand[i] = i32::from_le_bytes(raw[o + 12..o + 16].try_into().unwrap());
        }
        let _ = self.qfam;
        Ok(())
    }
}

fn write_buf(dev: &Device, buf: &Buf, bytes: &[u8]) -> Result<(), String> {
    unsafe {
        let ptr = dev
            .map_memory(buf.memory, 0, buf.size, vk::MemoryMapFlags::empty())
            .map_err(vk_err)?;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr as *mut u8, bytes.len());
        dev.unmap_memory(buf.memory);
    }
    Ok(())
}

fn read_buf(dev: &Device, buf: &Buf, n: usize) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; n];
    unsafe {
        let ptr = dev
            .map_memory(buf.memory, 0, buf.size, vk::MemoryMapFlags::empty())
            .map_err(vk_err)?;
        std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr(), n);
        dev.unmap_memory(buf.memory);
    }
    Ok(out)
}

fn bytemuck_u32(v: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}
fn bytemuck_i32(v: &[i32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

impl Drop for VulkanMapper {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for b in [
                &self.genome,
                &self.keys,
                &self.pos,
                &self.coff,
                &self.clen,
                &self.reads,
                &self.out,
                &self.ubo,
            ] {
                self.device.destroy_buffer(b.buffer, None);
                self.device.free_memory(b.memory, None);
            }
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_descriptor_pool(self.desc_pool, None);
            self.device.destroy_descriptor_set_layout(self.desc_layout, None);
            self.device.destroy_shader_module(self.shader, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
