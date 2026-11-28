"""Molecule projections with the principal, rotor and rho axes (matplotlib)."""
import numpy as np

from .inertia import rx, ry, rz


def _plt():
    try:
        from matplotlib import pyplot as plt
    except ImportError as e:
        raise ImportError('Plotting needs matplotlib: pip install rotmoments[plot], '
                          'or pass noplots=True (-s on the command line).') from e
    return plt


def _view_rotation(j):
    """Rotation taking (a,b,c) into the frame of 3D view j (ab, ac, bc)."""
    if j == 0:
        return rx(np.pi/2)
    if j == 2:
        return rz(-np.pi/2)
    return np.eye(3)


def plot_molecule(a,pcoords,bond_matrix,distance_matrix,plot3d=False):
    """Draw the ab, ac and bc projections. Returns (figs, axes, state); state
    carries what plot_rotor needs to draw onto the same axes."""
    plt = _plt()
    mina = np.min(pcoords[:,0])
    minb = np.min(pcoords[:,1])
    minc = np.min(pcoords[:,2])

    if not plot3d:
        a_text = 12-((np.max(pcoords[:,0])-mina)//3)
        b_text = 12-((np.max(pcoords[:,1])-minb)//3)
        c_text = 12-((np.max(pcoords[:,2])-minc)//3)
        fig0,ax0 = plt.subplots(figsize=(6*2,4*2),dpi=300)
        fig1,ax1 = plt.subplots(figsize=(6*2,4*2),dpi=300)
        fig2,ax2 = plt.subplots(figsize=(6*2,4*2),dpi=300)
        axes = [ax0,ax1,ax2]



        for i,(atom,(aa,bb,cc)) in enumerate(zip(a,pcoords[:])):
            ax0.add_patch(plt.Circle((aa,bb),atom.vdw/6,color=atom.color,ec='black',zorder=(cc+minc)+100))
            ax0.annotate(f'{atom.label}{i}',xy=(aa,bb),ha='center',va='center',zorder=(cc+minc)+100,fontsize=max(a_text,b_text))
            ax1.add_patch(plt.Circle((aa,cc),atom.vdw/6,color=atom.color,ec='black',zorder=-(bb+minb)+100))
            ax1.annotate(f'{atom.label}{i}',xy=(aa,cc),ha='center',va='center',zorder=-(bb+minb)+100,fontsize=max(a_text,c_text))
            ax2.add_patch(plt.Circle((bb,cc),atom.vdw/6,color=atom.color,ec='black',zorder=(aa+mina)+100))
            ax2.annotate(f'{atom.label}{i}',xy=(bb,cc),ha='center',va='center',zorder=(aa+mina)+100,fontsize=max(b_text,c_text))
        for i in range(len(a)):
            for j in range(i,len(a)):
                if bond_matrix[i,j]:
                    aa1 = pcoords[i,0]
                    bb1 = pcoords[i,1]
                    cc1 = pcoords[i,2]
                    aa2 = pcoords[j,0]
                    bb2 = pcoords[j,1]
                    cc2 = pcoords[j,2]
                    ax0.plot([aa1,aa2],[bb1,bb2],color='black',zorder=min(cc1,cc2)+minc+99.9)
                    ax1.plot([aa1,aa2],[cc1,cc2],color='black',zorder=-(max(bb1,bb2)+minb)+99.9)
                    ax2.plot([bb1,bb2],[cc1,cc2],color='black',zorder=min(aa1,aa2)+mina+99.9)

        ax0.set_xlabel('a (A)',loc='right')
        ax0.set_ylabel('b (A)',loc='top')
        ax1.set_xlabel('a (A)',loc='right')
        ax1.set_ylabel('c (A)',loc='top')
        ax2.set_xlabel('b (A)',loc='right')
        ax2.set_ylabel('c (A)',loc='top')

        for ax in axes:
            ax.set_aspect('equal')
            ax.tick_params(axis='both',direction='inout',zorder=-1,grid_color='k',grid_alpha=0.3,grid_linestyle=':',grid_zorder=-1)
            ax.grid()
            ax.spines['left'].set_position('zero')
            ax.spines['left'].set_zorder(-1)
            ax.spines['bottom'].set_position('zero')
            ax.spines['bottom'].set_zorder(-1)
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
    else:
        a_text = 10-((np.max(pcoords[:,0])-mina)//2)
        b_text = 10-((np.max(pcoords[:,1])-minb)//2)
        c_text = 10-((np.max(pcoords[:,2])-minc)//2)
        fig0 = plt.Figure(figsize=(6*2,4*2),dpi=300)
        fig1 = plt.Figure(figsize=(6*2,4*2),dpi=300)
        fig2 = plt.Figure(figsize=(6*2,4*2),dpi=300)

        ax0 = fig0.add_subplot(projection='3d')
        ax1 = fig1.add_subplot(projection='3d')
        ax2 = fig2.add_subplot(projection='3d')
        axes = [ax0,ax1,ax2]

        u = np.linspace(0,2*np.pi,100)
        v = np.linspace(0,np.pi,100)
        for j,ax in enumerate(axes):
            ax.computed_zorder=False
            for i,(atom,coords) in enumerate(zip(a,pcoords[:])):
                rotation = _view_rotation(j)
                (xx,yy,zz) = rotation @ coords
                x = atom.vdw/6*np.outer(np.cos(u),np.sin(v))+xx
                y = atom.vdw/6*np.outer(np.sin(u),np.sin(v))+yy
                z = atom.vdw/6*np.outer(np.ones(np.size(u)),np.cos(v))+zz
                ax.plot_surface(x,y,z,color=atom.color,zorder=-yy)
                ax.text(xx,
                        yy,
                        zz,f'{atom.label}{i}',ha='center',va='center',zorder=-yy+atom.vdw/6+0.01,fontsize=min(a_text,min(b_text,c_text)))
            for i in range(len(a)):
                for k in range(i+1,len(a)):
                    if bond_matrix[i,k]:
                        cc1 = pcoords[i,:]
                        cc2 = pcoords[k,:]
                        bl = distance_matrix[i,k]
                        bond = np.linspace(0,bl,100)
                        radius = 0.05
                        (xx1,yy1,zz1) = rotation @ cc1
                        (xx2,yy2,zz2) = rotation @ cc2
                        tt,z = np.meshgrid(u,bond)
                        x = radius*np.cos(tt)
                        y = radius*np.sin(tt)
                        xyz = np.asarray([np.ravel(x),np.ravel(y),np.ravel(z)])
                        theta = np.arccos((zz2-zz1)/bl)
                        phi = np.arctan2((yy2-yy1),(xx2-xx1))
                        xyz = rz(phi) @ ry(theta) @ xyz
                        x = xyz[0,:].reshape(100,100) + xx1
                        y = xyz[1,:].reshape(100,100) + yy1
                        z = xyz[2,:].reshape(100,100) + zz1
                        if yy1 >= yy2:
                            zorder = yy1 + a[i].vdw/6 + .05
                        else:
                            zorder = yy2 + a[k].vdw/6 + 0.05
                        ax.plot_surface(x,y,z,color='#dddddd',zorder=-zorder)
            ax.set_aspect('equal')
            ax.set_axis_off()
            xmin,xmax = ax.get_xlim()
            ymin,ymax = ax.get_ylim()
            zmin,zmax = ax.get_zlim()
            ax.plot(np.linspace(xmin,xmax,50),np.zeros(50),np.zeros(50),color='#00000088',zorder=-1000,lw=0.5)
            ax.plot(np.zeros(50),np.linspace(ymin,ymax,50),np.zeros(50),color='#00000088',zorder=-1000,lw=0.5)
            ax.plot(np.zeros(50),np.zeros(50),np.linspace(zmin,zmax,50),color='#00000088',zorder=-1000,lw=0.5)

            if(j==0):
                ax.text(xmax,.02*ymax,0.02*zmax,'a')
                ax.text(.02*xmax,-ymax,-0.02*zmax,'c')
                ax.text(.02*xmax,.02*ymax,zmax,'b')
            elif(j==1):
                ax.text(xmax,.02*ymax,0.02*zmax,'a')
                ax.text(.02*xmax,ymax,0.02*zmax,'b')
                ax.text(.02*xmax,.02*ymax,zmax,'c')
            elif(j==2):
                ax.text(xmax,.02*ymax,0.02*zmax,'b')
                ax.text(.02*xmax,-ymax,0.02*zmax,'a')
                ax.text(.02*xmax,.02*ymax,zmax,'c')

            ax.set_xlim(xmin/1.25,xmax/1.25)
            ax.set_ylim(ymin/1.25,ymax/1.25)
            ax.set_zlim(zmin/1.25,zmax/1.25)
            ax.view_init(elev=20,roll=0,azim=-80)

    state = {'mins' : [mina,minb,minc]}
    if plot3d:
        state['lims'] = (xmax,ymax,zmax)
    return [fig0,fig1,fig2],[ax0,ax1,ax2],state


#line colors of rotors 1, 2, ... when there are several (cycled)
ROTOR_COLORS = ['#d62728','#1f77b4','#2ca02c','#9467bd','#ff7f0e','#8c564b']


def plot_rotor(axes,state,rho_norm,rotor_axis,axis_point,plot3d=False,number=None):
    """Add the rho and rotor axes to the axes made by plot_molecule. With a
    1-based rotor number the lines share the rotor's color (axis solid, rho
    dashed) and are labeled with it; without, rho is red and the axis blue."""
    if number is None:
        rho_kw = dict(color='red',label=r'$\rho$')
        axis_kw = dict(color='blue',label='Rotor axis')
    else:
        color = ROTOR_COLORS[(number-1) % len(ROTOR_COLORS)]
        rho_kw = dict(color=color,ls='--',label=rf'$\rho_{number}$')
        axis_kw = dict(color=color,label=f'Rotor {number} axis')
    mins = state['mins']
    if plot3d:
        xmax,ymax,zmax = state['lims']
    if not plot3d:
        for ax,i1,i2,i3 in zip(axes,[0,0,1],[1,2,2],[2,1,0]):
            xmin,xmax = ax.get_xlim()
            ymin,ymax = ax.get_ylim()
            mm = rho_norm[i2]/rho_norm[i1]
            ax.plot([xmin,xmax],[mm*xmin,mm*xmax],zorder=mins[i3]+99.9,**rho_kw)
            mx0 = axis_point[i1]
            my0 = axis_point[i2]
            mslope = (rotor_axis[i2]/rotor_axis[i1])
            ax.plot([xmin,xmax],[mslope*(xmin-mx0)+my0,mslope*(xmax-mx0)+my0],zorder=mins[i3]+99.9,**axis_kw)
            ax.set_xlim(xmin,xmax)
            ax.set_ylim(ymin,ymax)
            ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1.0,1.0))
    else:
        for j,ax in enumerate(axes):
            sf = max(xmax,max(ymax,zmax))
            rotation = _view_rotation(j)
            rho_r = rotation @ rho_norm
            rotor_r = rotation @ rotor_axis
            rotor_com = rotation @ axis_point
            xx = np.linspace(-10*sf*rho_r[0],10*sf*rho_r[0],100)
            yy = np.linspace(-10*sf*rho_r[1],10*sf*rho_r[1],100)
            zz = np.linspace(-10*sf*rho_r[2],10*sf*rho_r[2],100)
            ax.plot(xx,yy,zz,zorder=-1000,**rho_kw)
            xx = np.linspace(-10*sf*rotor_r[0]+rotor_com[0],10*sf*rotor_r[0]+rotor_com[0],100)
            yy = np.linspace(-10*sf*rotor_r[1]+rotor_com[1],10*sf*rotor_r[1]+rotor_com[1],100)
            zz = np.linspace(-10*sf*rotor_r[2]+rotor_com[2],10*sf*rotor_r[2]+rotor_com[2],100)
            ax.plot(xx,yy,zz,zorder=-1000,**axis_kw)

            ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1.0,1.0))



def bond_matrix(atoms,distance_matrix):
    """Boolean matrix of plotted bonds: distance below the larger vdW radius."""
    vdw = np.asarray([x.vdw for x in atoms])
    return distance_matrix < np.maximum(vdw[None,:],vdw[:,None])


def plot_result(result,plot3d=False):
    """Draw the molecule, and the rho and rotor axes of each rotor of the Result.
    Returns (figs, axes)."""
    distance_matrix = result.distance_matrix
    figs,axes,state = plot_molecule(result.atoms,result.pas_coords,
                                    bond_matrix(result.atoms,distance_matrix),
                                    distance_matrix,plot3d)
    several = len(result.rotors) > 1
    for n,rot in enumerate(result.rotors):
        plot_rotor(axes,state,rot.rho_direction,rot.axis,rot.axis_point,plot3d,n+1 if several else None)
    return figs,axes


def save_figures(figs,plotfile):
    for fig,suffix in zip(figs,['ab','ac','bc']):
        fig.savefig(plotfile+f"-{suffix}.png",bbox_inches='tight')
