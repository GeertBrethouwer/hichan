!
! nonlinear terms and the low-storage RK3 time step
!
!   u^{q+1} = u^q + dt [ gam_q N^q + zet_q N^{q-1} ] - beta_q dt grad p^{q+1}
!
! N contains the advection terms (pseudo-spectral, 3/2-rule dealiasing in x and z),
! the explicit viscous terms and the mean pressure gradient (Sec. 2.3, Appendix B.1).
! Scalars use the theta-method for diffusion (Eqs. (9)-(13)); theta = 0 puts the
! diffusion into N (RK3).
!
module mod_rk
  use mpi
  use mod_types
  use mod_param
  use mod_decomp , only: nkx,nkz,nzA,nyA,yA_lo,zA_lo
  use mod_fields
  use mod_fft    , only: fwd_fft,bwd_fft,bwd_start,bwd_finish,fwd_launch,pipe_sync,trace,host_wait
  use mod_timer  , only: tic,toc,tm_nl,tm_dt,tm_vsolve,tm_ssolve,tm_fft
  use mod_ysolve , only: deriv1,deriv1m,add_lap,pressure_step,scalar_solve,cfr_correct,kxv,kzv,mean_owner,i00,j00, &
                         set_implicit_guess,pressure_step_implicit,cfr_correct_implicit,mean_gradient_max, &
                         vv_rhs_terms,vv_step,vv_cfr,phv,om
  use mod_compact, only: kappa1,lam2max
  implicit none
  private
  public :: init_rk,rk_step,nonlinear,dpdx_applied,dyc_d,impl_nit,impl_res,extra_forcing,extra_scalar_forcing,t_stage
  !
  ! optional body force added to the momentum right-hand sides (nu, nv, nw) at the time t_stage of the
  ! RK substage; not associated in production runs (used by the manufactured-solution test, tests/mms.f90)
  !
  abstract interface
    subroutine forcing_iface(t,fu,fv,fw)
      import :: rp
      real(rp), intent(in) :: t
      complex(rp), intent(inout) :: fu(:,:,:),fv(:,:,:),fw(:,:,:)
    end subroutine forcing_iface
    subroutine scalar_forcing_iface(t,n,fs)
      import :: rp
      real(rp), intent(in) :: t
      integer , intent(in) :: n
      complex(rp), intent(inout) :: fs(:,:,:)
    end subroutine scalar_forcing_iface
  end interface
  procedure(forcing_iface), pointer :: extra_forcing => null()
  procedure(scalar_forcing_iface), pointer :: extra_scalar_forcing => null()  ! same, for scalar n
  real(rp) :: t_stage = 0._rp
  real(rp) :: dpdx_applied = 0._rp
  integer  :: impl_nit = 0          ! iterations of the implicit coupling in the last substep
  real(rp) :: impl_res = 0._rp      ! relative change of v in the last iteration
  real(rp), allocatable :: dyc_d(:)
contains
  subroutine init_rk
    use mod_compact, only: dyc
    implicit none
    allocate(dyc_d,source=dyc)
    !$acc enter data copyin(dyc_d)
  end subroutine init_rk
  !
  subroutine spec_mul(f,g,ax,az)
    ! g = i (ax*kx + az*kz) f
    implicit none
    complex(rp), intent(in)  :: f(nkx,nkz,ny)
    complex(rp), intent(out) :: g(nkx,nkz,ny)
    real(rp), intent(in) :: ax,az
    integer :: i,j,k
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,ny
      do j=1,nkz
        do i=1,nkx
          g(i,j,k) = cmplx(0._rp,ax*kxv(i)+az*kzv(j),rp)*f(i,j,k)
        end do
      end do
    end do
  end subroutine spec_mul
  !
  subroutine spec_axpy(f,g,ax,az,c)
    ! g = c*g + i (ax*kx + az*kz) f
    implicit none
    complex(rp), intent(in)    :: f(nkx,nkz,ny)
    complex(rp), intent(inout) :: g(nkx,nkz,ny)
    real(rp), intent(in) :: ax,az,c
    integer :: i,j,k
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,ny
      do j=1,nkz
        do i=1,nkx
          g(i,j,k) = c*g(i,j,k) + cmplx(0._rp,ax*kxv(i)+az*kzv(j),rp)*f(i,j,k)
        end do
      end do
    end do
  end subroutine spec_axpy
  !
  subroutine spec_source(f,g,qc,qu)
    ! g = qc + qu*f (qc in the mean mode)
    implicit none
    complex(rp), intent(in)  :: f(nkx,nkz,ny)
    complex(rp), intent(out) :: g(nkx,nkz,ny)
    real(rp), intent(in) :: qc,qu
    integer :: i,j,k
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,ny
      do j=1,nkz
        do i=1,nkx
          g(i,j,k) = qu*f(i,j,k)
        end do
      end do
    end do
    if(mean_owner .and. qc /= 0._rp) then
      !$acc parallel loop default(present) async(1)
      do k=1,ny
        g(i00,j00,k) = g(i00,j00,k) + qc
      end do
    end if
  end subroutine spec_source
  !
  subroutine phys_prod(a,b,c,fac,accum)
    ! c = fac*a*b (accum = .false.) or c = c + fac*a*b
    implicit none
    real(rp), intent(in) :: a(mx,nzA,nyA),b(mx,nzA,nyA),fac
    real(rp), intent(inout) :: c(mx,nzA,nyA)
    logical, intent(in) :: accum
    integer :: i,j,k
    if(accum) then
      !$acc parallel loop collapse(3) default(present) async(1)
      do k=1,nyA
        do j=1,nzA
          do i=1,mx
            c(i,j,k) = c(i,j,k) + fac*a(i,j,k)*b(i,j,k)
          end do
        end do
      end do
    else
      !$acc parallel loop collapse(3) default(present) async(1)
      do k=1,nyA
        do j=1,nzA
          do i=1,mx
            c(i,j,k) = fac*a(i,j,k)*b(i,j,k)
          end do
        end do
      end do
    end if
  end subroutine phys_prod
  !
  subroutine advect(f,fac,metric)
    ! ap = fac*(u df/dx + v df/dy + w df/dz) in physical space (advective form);
    ! metric: d/dy through the uniform computational grid (deriv1m) instead of the compact D1
    implicit none
    complex(rp), intent(in)  :: f(nkx,nkz,ny)
    real(rp)   , intent(in)  :: fac
    logical    , intent(in)  :: metric
    call spec_mul(f,tmp1,1._rp,0._rp)
    call bwd_fft(tmp1,gp(:,:,:,1))
    call phys_prod(up,gp(:,:,:,1),ap,fac,.false.)
    if(metric) then
      call deriv1m(f,tmp1)
    else
      call deriv1(f,tmp1)
    end if
    call bwd_fft(tmp1,gp(:,:,:,1))
    call phys_prod(vp,gp(:,:,:,1),ap,fac,.true.)
    call spec_mul(f,tmp1,0._rp,1._rp)
    call bwd_fft(tmp1,gp(:,:,:,1))
    call phys_prod(wp,gp(:,:,:,1),ap,fac,.true.)
  end subroutine advect
  !
  subroutine add_flux_div(f,nf,fac,metric)
    ! nf <- nf + fac*div(u f) (divergence form; up, vp, wp hold the velocity in physical space)
    implicit none
    complex(rp), intent(in)    :: f(nkx,nkz,ny)
    complex(rp), intent(inout) :: nf(nkx,nkz,ny)
    real(rp)   , intent(in)    :: fac
    logical    , intent(in)    :: metric
    integer :: i,j,k
    call bwd_fft(f,gp(:,:,:,1))
    call phys_prod(up,gp(:,:,:,1),gp(:,:,:,2),1._rp,.false.)
    call fwd_fft(gp(:,:,:,2),tmp1)
    call spec_axpy(tmp1,nf,fac,0._rp,1._rp)             ! + fac i kx (u f)
    call phys_prod(wp,gp(:,:,:,1),gp(:,:,:,2),1._rp,.false.)
    call fwd_fft(gp(:,:,:,2),tmp1)
    call spec_axpy(tmp1,nf,0._rp,fac,1._rp)             ! + fac i kz (w f)
    call phys_prod(vp,gp(:,:,:,1),gp(:,:,:,2),1._rp,.false.)
    call fwd_fft(gp(:,:,:,2),tmp1)
    if(metric) then
      call deriv1m(tmp1,tmp2)
    else
      call deriv1(tmp1,tmp2)
    end if
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,ny
      do j=1,nkz
        do i=1,nkx
          nf(i,j,k) = nf(i,j,k) + fac*tmp2(i,j,k)       ! + fac D1 (v f)
        end do
      end do
    end do
  end subroutine add_flux_div
  !
  subroutine nonlinear(is_first,dtnew)
    implicit none
    logical , intent(in)  :: is_first
    real(rp), intent(out) :: dtnew
    integer :: n,i,j,k
    real(rp) :: qc,qu,fa
    logical  :: skew
    if(tr_overlap .and. trim(nl_form) == 'rotational' .and. (nscal == 0 .or. trim(scal_form) == 'advective')) then
      call nonlinear_pipe(is_first,dtnew)    ! the same terms, transposes overlapped with the FFTs
    else
    call bwd_fft(u,up)
    call bwd_fft(v,vp)
    call bwd_fft(w,wp)
    dtnew = dt
    if(is_first .and. .not.fixed_dt) then
      call tic(tm_dt); dtnew = compute_dt(); call toc(tm_dt)
    end if
    !
    ! scalars first (only up, vp, wp are needed)
    !
    !
    ! scal_form: 'advective' -u.grad(s), 'divergence' -div(u s), 'skew' the average of both. With
    ! div(u) = 0 they are equal analytically. The skew-symmetric form conserves the scalar variance
    ! discretely: exactly in x and z (Fourier, dealiased), and in y because its d/dy is taken on the
    ! uniform computational grid and mapped (deriv1m), which is skew-adjoint in the interior; the
    ! compact D1 computed directly on a stretched grid is not
    !
    skew = .false.
    select case(scal_form)
    case('divergence')
      fa = 0._rp
    case('skew')
      fa = 0.5_rp; skew = .true.
    case default
      fa = 1._rp
    end select
    do n=1,nscal
      qc = ssrc_const(n); qu = ssrc_u(n)/ubulk
      if(fa > 0._rp) then
        call advect(s(:,:,:,n),-fa,skew)
        if(qc /= 0._rp .or. qu /= 0._rp) then
          !$acc parallel loop collapse(3) default(present) async(1)
          do k=1,nyA
            do j=1,nzA
              do i=1,mx
                ap(i,j,k) = ap(i,j,k) + qc + qu*up(i,j,k)
              end do
            end do
          end do
        end if
        call fwd_fft(ap,ns(:,:,:,n))
      else
        ! divergence form: no advective part to transform; the (linear) sources are set in spectral space
        call spec_source(u,ns(:,:,:,n),qc,qu)
      end if
      if(fa < 1._rp) call add_flux_div(s(:,:,:,n),ns(:,:,:,n),fa-1._rp,skew)
      if(scal_theta(n) == 0._rp) call add_lap(s(:,:,:,n),ns(:,:,:,n),diff(n),tmp1)
      if(associated(extra_scalar_forcing)) call extra_scalar_forcing(t_stage,n,ns(:,:,:,n))
    end do
    !
    ! momentum
    !
    if(trim(nl_form) == 'advective') then
      call advect(u,-1._rp,.false.)
      call fwd_fft(ap,nu)
      call advect(v,-1._rp,.false.)
      call fwd_fft(ap,nv)
      call advect(w,-1._rp,.false.)
      call fwd_fft(ap,nw)
    else
      ! omega_x = dw/dy - dv/dz
      call deriv1(w,tmp1)
      call spec_axpy(v,tmp1,0._rp,-1._rp,1._rp)
      call bwd_fft(tmp1,gp(:,:,:,1))
      ! omega_y = du/dz - dw/dx
      call spec_mul(u,tmp1,0._rp,1._rp)
      call spec_axpy(w,tmp1,-1._rp,0._rp,1._rp)
      call bwd_fft(tmp1,gp(:,:,:,2))
      ! omega_z = dv/dx - du/dy
      call deriv1(u,tmp1)
      call spec_axpy(v,tmp1,1._rp,0._rp,-1._rp)
      call bwd_fft(tmp1,gp(:,:,:,3))
      ! N = u x omega
      call phys_prod(vp,gp(:,:,:,3),ap, 1._rp,.false.)
      call phys_prod(wp,gp(:,:,:,2),ap,-1._rp,.true.)
      call fwd_fft(ap,nu)
      call phys_prod(wp,gp(:,:,:,1),ap, 1._rp,.false.)
      call phys_prod(up,gp(:,:,:,3),ap,-1._rp,.true.)
      call fwd_fft(ap,nv)
      call phys_prod(up,gp(:,:,:,2),ap, 1._rp,.false.)
      call phys_prod(vp,gp(:,:,:,1),ap,-1._rp,.true.)
      call fwd_fft(ap,nw)
    end if
    end if  ! tr_overlap
    if(visc_theta == 0._rp .and. ns_method /= 'vv') then
      call add_lap(u,nu,visc,tmp1)
      call add_lap(v,nv,visc,tmp1)
      call add_lap(w,nw,visc,tmp1)
    end if
    !
    ! buoyancy (Boussinesq): - sum_n ri(n) s_n e_g, explicit (RK3) with the scalars of this stage
    !
    do n=1,nscal
      if(ri(n) /= 0._rp) call add_buoyancy(s(:,:,:,n),-ri(n)*gvec(:))
    end do
    if(forcing == 'cpg' .and. mean_owner) then
      !$acc parallel loop default(present) async(1)
      do k=1,ny
        nu(i00,j00,k) = nu(i00,j00,k) + dpdx
      end do
    end if
    if(associated(extra_forcing)) call extra_forcing(t_stage,nu,nv,nw)
    !
    ! velocity-vorticity method: right-hand sides h_g (in nu) and h_v (in nv) of Eqs. (14), (17)
    !
    if(ns_method == 'vv') call vv_rhs_terms(nu,nv,nw)
  end subroutine nonlinear
  !
  subroutine nonlinear_pipe(is_first,dtnew)
    !
    ! The transforms of nonlinear() for nl_form = 'rotational' and scal_form = 'advective', pipelined (tr_overlap,
    ! see mod_fft): while the network transposes field k + 1, queue 1 does the FFTs and products of field k. The
    ! terms are computed with the same operations in the same order as in nonlinear(), so the results are
    ! identical. tmp1 and tmp2 hold the spectral inputs of the backward transforms in turn; an input is
    ! overwritten only after the transform that reads it has finished (bwd_finish).
    !
    implicit none
    logical , intent(in)  :: is_first
    real(rp), intent(out) :: dtnew
    integer :: n,i,j,k,id1,id2,id3
    real(rp) :: qc,qu
    call trace('nl_pipe   ',0,1,.false.)
    call tic(tm_fft)
    ! velocities
    call bwd_start(u,id1)
    call bwd_start(v,id2)
    call bwd_finish(id1,up)
    call bwd_start(w,id3)
    call bwd_finish(id2,vp)
    call bwd_finish(id3,wp)
    dtnew = dt
    if(is_first .and. .not.fixed_dt) then
      call trace('compute_dt',0,1,.false.)
      call tic(tm_dt); dtnew = compute_dt(); call toc(tm_dt)
      call trace('compute_dt',0,1,.true.)
    end if
    ! scalars: -u.grad(s) + sources
    do n=1,nscal
      qc = ssrc_const(n); qu = ssrc_u(n)/ubulk
      call spec_mul(s(:,:,:,n),tmp1,1._rp,0._rp)
      call bwd_start(tmp1,id1)                     ! ds/dx
      call deriv1(s(:,:,:,n),tmp2)
      call bwd_start(tmp2,id2)                     ! ds/dy
      call bwd_finish(id1,gp(:,:,:,1))
      call spec_mul(s(:,:,:,n),tmp1,0._rp,1._rp)
      call bwd_start(tmp1,id3)                     ! ds/dz
      call bwd_finish(id2,gp(:,:,:,2))
      call bwd_finish(id3,gp(:,:,:,3))
      call phys_prod(up,gp(:,:,:,1),ap,-1._rp,.false.)
      call phys_prod(vp,gp(:,:,:,2),ap,-1._rp,.true.)
      call phys_prod(wp,gp(:,:,:,3),ap,-1._rp,.true.)
      if(qc /= 0._rp .or. qu /= 0._rp) then
        !$acc parallel loop collapse(3) default(present) async(1)
        do k=1,nyA
          do j=1,nzA
            do i=1,mx
              ap(i,j,k) = ap(i,j,k) + qc + qu*up(i,j,k)
            end do
          end do
        end do
      end if
      call fwd_launch(ap,ns(:,:,:,n))              ! its transpose runs during the next transforms
      if(scal_theta(n) == 0._rp .or. associated(extra_scalar_forcing)) then
        call pipe_sync                             ! ns is needed now
        if(scal_theta(n) == 0._rp) call add_lap(s(:,:,:,n),ns(:,:,:,n),diff(n),tmp1)
        if(associated(extra_scalar_forcing)) call extra_scalar_forcing(t_stage,n,ns(:,:,:,n))
      end if
    end do
    ! momentum: N = u x omega
    call deriv1(w,tmp1)
    call spec_axpy(v,tmp1,0._rp,-1._rp,1._rp)
    call bwd_start(tmp1,id1)                       ! omega_x = dw/dy - dv/dz
    call spec_mul(u,tmp2,0._rp,1._rp)
    call spec_axpy(w,tmp2,-1._rp,0._rp,1._rp)
    call bwd_start(tmp2,id2)                       ! omega_y = du/dz - dw/dx
    call bwd_finish(id1,gp(:,:,:,1))
    call deriv1(u,tmp1)
    call spec_axpy(v,tmp1,1._rp,0._rp,-1._rp)
    call bwd_start(tmp1,id3)                       ! omega_z = dv/dx - du/dy
    call bwd_finish(id2,gp(:,:,:,2))
    call bwd_finish(id3,gp(:,:,:,3))
    call phys_prod(vp,gp(:,:,:,3),ap, 1._rp,.false.)
    call phys_prod(wp,gp(:,:,:,2),ap,-1._rp,.true.)
    call fwd_launch(ap,nu)
    call phys_prod(wp,gp(:,:,:,1),ap, 1._rp,.false.)
    call phys_prod(up,gp(:,:,:,3),ap,-1._rp,.true.)
    call fwd_launch(ap,nv)
    call phys_prod(up,gp(:,:,:,2),ap, 1._rp,.false.)
    call phys_prod(vp,gp(:,:,:,1),ap,-1._rp,.true.)
    call fwd_launch(ap,nw)
    call pipe_sync
    call toc(tm_fft)
  end subroutine nonlinear_pipe
  !
  subroutine add_buoyancy(f,b)
    ! (nu,nv,nw) <- (nu,nv,nw) + b(1:3)*f
    implicit none
    complex(rp), intent(in) :: f(nkx,nkz,ny)
    real(rp), intent(in) :: b(3)
    real(rp) :: bx,by,bz
    integer :: i,j,k
    bx = b(1); by = b(2); bz = b(3)
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,ny
      do j=1,nkz
        do i=1,nkx
          nu(i,j,k) = nu(i,j,k) + bx*f(i,j,k)
          nv(i,j,k) = nv(i,j,k) + by*f(i,j,k)
          nw(i,j,k) = nw(i,j,k) + bz*f(i,j,k)
        end do
      end do
    end do
  end subroutine add_buoyancy
  !
  real(rp) function compute_dt()
    !
    ! RK3 stability: |lambda dt| < sqrt(3) on the imaginary axis (advection) and < 2.51 on the real axis
    ! (explicit diffusion) with 3 stages; sqrt(8) and 2.79 with 4 stages (cfl, cfl_visc are absolute limits)
    !
    implicit none
    real(rp) :: cmax,kxm,kzm,dta,dtv,nmax
    integer :: i,j,k,n,ierr
    kxm = pi*nx/lx
    kzm = pi*nz/lz
    cmax = 0._rp
    !$acc parallel loop collapse(3) default(present) reduction(max:cmax) async(1)
    do k=1,nyA
      do j=1,nzA
        do i=1,mx
          cmax = max(cmax,abs(up(i,j,k))*kxm + abs(wp(i,j,k))*kzm + abs(vp(i,j,k))*kappa1/dyc_d(yA_lo+k-1))
        end do
      end do
    end do
    call host_wait(1,'compute_dt')
    call trace('dt_allred ',0,1,.false.)
    call MPI_ALLREDUCE(MPI_IN_PLACE,cmax,1,MPI_DOUBLE_PRECISION,MPI_MAX,MPI_COMM_WORLD,ierr)
    call trace('dt_allred ',0,1,.true.)
    dta = cfl/max(cmax,1.e-12_rp)
    !
    ! the theta-method is unconditionally stable for theta >= 1/2; for theta < 1/2 the
    ! explicit part limits the time step (effective diffusivity (1-2 theta)*nu)
    !
    nmax = visc*max(0._rp,1._rp-2._rp*merge(1._rp,visc_theta,ns_method == 'vv'))
    do n=1,nscal
      nmax = max(nmax,diff(n)*max(0._rp,1._rp-2._rp*scal_theta(n)))
    end do
    if(nmax > 0._rp) then
      dtv = cfl_visc/(nmax*(kxm**2+kzm**2+lam2max))
    else
      dtv = huge(1._rp)
    end if
    compute_dt = min(dta,dtv,dt_max)
    !
    ! internal gravity waves: |lambda| <= N, N^2 = |ri| |dS/dy| (mean stratification)
    !
    do n=1,nscal
      if(ri(n) /= 0._rp) then
        nmax = sqrt(abs(ri(n))*mean_gradient_max(s(:,:,:,n)))
        if(nmax > 0._rp) compute_dt = min(compute_dt,cfl/nmax)
      end if
    end do
  end function compute_dt
  !
  subroutine update(f,nf,nfo,dtg,dtz)
    ! f = f + dtg*nf + dtz*nfo ; nfo = nf
    implicit none
    complex(rp), intent(inout) :: f(nkx,nkz,ny),nfo(nkx,nkz,ny)
    complex(rp), intent(in) :: nf(nkx,nkz,ny)
    real(rp), intent(in) :: dtg,dtz
    integer :: i,j,k
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,ny
      do j=1,nkz
        do i=1,nkx
          f(i,j,k)   = f(i,j,k) + dtg*nf(i,j,k) + dtz*nfo(i,j,k)
          nfo(i,j,k) = nf(i,j,k)
        end do
      end do
    end do
  end subroutine update
  !
  subroutine rhs_theta(f,nf,nfo,dtg,dtz,cexp)
    !
    ! right-hand side of the theta-method, Eq. (13):
    !   f <- f + dtg*nf + dtz*nfo + cexp*(D2 - k^2) f ,   nfo <- nf
    !
    implicit none
    complex(rp), intent(inout) :: f(nkx,nkz,ny),nfo(nkx,nkz,ny)
    complex(rp), intent(in) :: nf(nkx,nkz,ny)
    real(rp), intent(in) :: dtg,dtz,cexp
    integer :: i,j,k
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,ny
      do j=1,nkz
        do i=1,nkx
          tmp2(i,j,k) = f(i,j,k) + dtg*nf(i,j,k) + dtz*nfo(i,j,k)
          nfo(i,j,k)  = nf(i,j,k)
        end do
      end do
    end do
    if(cexp /= 0._rp) call add_lap(f,tmp2,cexp,tmp1)
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,ny
      do j=1,nkz
        do i=1,nkx
          f(i,j,k) = tmp2(i,j,k)
        end do
      end do
    end do
  end subroutine rhs_theta
  !
  subroutine rk_step(time,dtcur)
    implicit none
    real(rp), intent(inout) :: time,dtcur
    integer :: q,n
    real(rp) :: dtn,dtg,dtz,dtb,c,dpe,th
    t_stage = time
    do q=1,rk_stages
      if(q > 1) t_stage = t_stage + rk_bet(q-1)*dtcur   ! substage times (3 stages: t, t + 8/15 dt, t + 2/3 dt)
      call tic(tm_nl)
      call nonlinear(q == 1,dtn)
      call toc(tm_nl)
      if(q == 1) then
        !
        ! dtcur: time step of the previous step (initially the input dt, or the dt of the restart file);
        ! dtn: stability limit (or the fixed dt). An adaptive dt grows by at most dt_growth per step,
        ! so a run starts with the (small) input dt and does not jump to dt_max, e.g. from rest.
        !
        if(fixed_dt) then
          dtcur = dtn
        else if(visc_theta > 0._rp .or. ns_method == 'vv') then
          !
          ! keep dt piecewise constant: the influence matrices of the implicit scheme
          ! depend on dt and are recomputed only when it changes
          !
          if(dtcur > dtn) then
            dtcur = 0.95_rp*dtn
          else if(dtcur < 0.8_rp*dtn) then
            dtcur = min(0.95_rp*dtn,dt_growth*dtcur)
          end if
        else
          dtcur = min(dtn,dt_growth*dtcur)
        end if
      end if
      dtg = rk_gam(q)*dtcur
      dtz = rk_zet(q)*dtcur
      dtb = rk_bet(q)*dtcur
      !
      ! velocity: r^q, then pressure / influence-matrix step
      !
      if(ns_method == 'vv') then
        !
        ! velocity-vorticity method, Eqs. (30)-(32): (I - b dt L) f = (I + a dt L) f^q + dt (gam h + zet h_old)
        !
        call rhs_theta(om ,nu,nuo,dtg,dtz,rk_asmr(q)*dtcur*visc)
        call rhs_theta(phv,nv,nvo,dtg,dtz,rk_asmr(q)*dtcur*visc)
        c = rk_bsmr(q)*dtcur*visc
        call tic(tm_vsolve)
        call vv_step(u,v,w,q,c)
        if(forcing == 'cfr') call vv_cfr(u,ubulk,dpe,dtb,c,q)
        call toc(tm_vsolve)
      else if(visc_theta == 0._rp) then
        call update(u,nu,nuo,dtg,dtz)
        call update(v,nv,nvo,dtg,dtz)
        call update(w,nw,nwo,dtg,dtz)
        call tic(tm_vsolve)
        call pressure_step(u,v,w)
        if(forcing == 'cfr') call cfr_correct(u,ubulk,dpe,dtb)
        call toc(tm_vsolve)
      else
        !
        ! implicit viscous terms (Appendix B.2)
        !
        call set_implicit_guess(v)
        call rhs_theta(u,nu,nuo,dtg,dtz,(1._rp-visc_theta)*dtb*visc)
        call rhs_theta(v,nv,nvo,dtg,dtz,(1._rp-visc_theta)*dtb*visc)
        call rhs_theta(w,nw,nwo,dtg,dtz,(1._rp-visc_theta)*dtb*visc)
        c = visc_theta*dtb*visc
        call tic(tm_vsolve)
        call pressure_step_implicit(u,v,w,q,c,impl_nit,impl_res)
        if(forcing == 'cfr') call cfr_correct_implicit(u,ubulk,dpe,dtb,c,q)
        call toc(tm_vsolve)
      end if
      if(forcing == 'cfr') then
        if(q == rk_stages) dpdx_applied = dpe
      else
        dpdx_applied = dpdx
      end if
      !
      ! scalars
      !
      do n=1,nscal
        th = scal_theta(n)
        if(th > 0._rp) then
          ! theta-method (Eqs. (9)-(13), B.2): r = s + dt(gam N + zet N_old) + (1-theta) beta dt kappa Lap(s)
          call rhs_theta(s(:,:,:,n),ns(:,:,:,n),nso(:,:,:,n),dtg,dtz,(1._rp-th)*dtb*diff(n))
          c = th*dtb*diff(n)
        else
          call update(s(:,:,:,n),ns(:,:,:,n),nso(:,:,:,n),dtg,dtz)
          c = 0._rp
        end if
        call tic(tm_ssolve)
        call scalar_solve(s(:,:,:,n),c,sbc_bot(n),sbc_top(n),sval_bot(n),sval_top(n),tmp1)
        call toc(tm_ssolve)
      end do
    end do
    !$acc wait(1)
    time = time + dtcur
  end subroutine rk_step
end module mod_rk
